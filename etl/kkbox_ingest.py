import os, zipfile, glob
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from azure.storage.blob import BlobServiceClient
import snowflake.connector

load_dotenv()

KAG_USER = os.getenv("KAGGLE_USERNAME")
KAG_KEY  = os.getenv("KAGGLE_KEY")
AZ_CS    = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZ_CONT  = os.getenv("AZURE_CONTAINER", "revguard-raw")
AZ_PREFIX= os.getenv("AZURE_PREFIX", "kkbox/raw")

SF_ACCOUNT  = os.getenv("SNOWFLAKE_ACCOUNT")
SF_USER     = os.getenv("SNOWFLAKE_USER")
SF_PASSWORD = os.getenv("SNOWFLAKE_PASSWORD")
SF_ROLE     = os.getenv("SNOWFLAKE_ROLE", "SYSADMIN")
SF_WH       = os.getenv("SNOWFLAKE_WAREHOUSE", "REV_WH")
SF_DB       = os.getenv("SNOWFLAKE_DATABASE", "REVGUARD")
SF_RAW      = os.getenv("SNOWFLAKE_SCHEMA_RAW", "RAW")

AZURE_SAS_TOKEN = os.getenv("AZURE_SAS_TOKEN")
AZURE_ACCOUNT   = os.getenv("AZURE_ACCOUNT")

DATA_DIR = Path("data/kkbox")
PARQ_DIR = DATA_DIR / "parquet"
PARQ_DIR.mkdir(parents=True, exist_ok=True)

def ensure_kaggle():
    kp = Path.home()/".kaggle"/"kaggle.json"
    kp.parent.mkdir(parents=True, exist_ok=True)
    if not kp.exists():
        import json
        if not (KAG_USER and KAG_KEY):
            raise RuntimeError("KAGGLE_USERNAME/KAGGLE_KEY manquants.")
        with kp.open("w") as f:
            json.dump({"username":KAG_USER, "key":KAG_KEY}, f)
        os.chmod(kp, 0o600)

def download():
    ensure_kaggle()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.system(f'kaggle competitions download -c kkbox-churn-prediction-challenge -p "{DATA_DIR}"')
    for zf in DATA_DIR.glob("*.zip"):
        with zipfile.ZipFile(zf, 'r') as z:
            z.extractall(DATA_DIR)

def pick(pattern):
    files = glob.glob(str(DATA_DIR / pattern))
    if not files:
        raise FileNotFoundError(pattern)
    files.sort(reverse=True)
    return Path(files[0])

def csv_to_parquet(src: Path, out: Path, parse_dates=None, dtypes=None, chunksize=1_000_000):
    import pyarrow as pa, pyarrow.parquet as pq
    parse_dates = parse_dates or {}
    dtypes = dtypes or {}
    writer = None
    total = 0

    # on force les dates en post-traitement pour garder le contrôle du format
    usecols = None  # ou liste de colonnes si tu veux en réduire
    for chunk in pd.read_csv(src, dtype=dtypes, usecols=usecols, chunksize=chunksize):
        for col, fmt in (parse_dates or {}).items():
            if col in chunk.columns:
                chunk[col] = pd.to_datetime(chunk[col], format=fmt, errors="coerce")

        # conversions numériques typiques KKBOX
        for c in ["num_25","num_50","num_75","num_985","num_100","num_unq","total_secs",
                  "payment_method_id","payment_plan_days","plan_list_price","actual_amount_paid",
                  "is_auto_renew","is_cancel","bd","registered_via","is_churn"]:
            if c in chunk.columns:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")

        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, table.schema, compression="snappy")
        writer.write_table(table)
        total += len(chunk)

    if writer is not None:
        writer.close()
    return total

def upload_blob(local_path: Path, dest_name: str):
    bsc = BlobServiceClient.from_connection_string(AZ_CS)
    cont = bsc.get_container_client(AZ_CONT)
    try:
        cont.create_container()
    except Exception:
        pass
    blob = cont.get_blob_client(f"{AZ_PREFIX}/{dest_name}")
    with open(local_path, "rb") as f:
        blob.upload_blob(f, overwrite=True)

def snowflake_exec(sql: str):
    conn = snowflake.connector.connect(
        account=SF_ACCOUNT, user=SF_USER, password=SF_PASSWORD,
        role=SF_ROLE, warehouse=SF_WH, database=SF_DB, schema=SF_RAW
    )
    try:
        cur = conn.cursor()
        cur.execute(sql)
        try:
            return cur.fetchall()
        except:
            return None
    finally:
        conn.close()

def create_raw_and_stage():
    snowflake_exec(f"CREATE DATABASE IF NOT EXISTS {SF_DB}")
    snowflake_exec(f"CREATE SCHEMA IF NOT EXISTS {SF_DB}.{SF_RAW}")
    snowflake_exec("CREATE OR REPLACE FILE FORMAT PARQUET_FF TYPE=PARQUET")
    if not (AZURE_SAS_TOKEN and AZURE_ACCOUNT):
        print("[WARN] AZURE_SAS_TOKEN/AZURE_ACCOUNT manquants : passe la création du STAGE.")
        return
    snowflake_exec(f"""
    CREATE OR REPLACE STAGE KKBOX_RAW
      URL='azure://{AZURE_ACCOUNT}.blob.core.windows.net/{AZ_CONT}'
      CREDENTIALS=(AZURE_SAS_TOKEN='{AZURE_SAS_TOKEN}')
    """ )

def copy_into():
    base = f"@KKBOX_RAW/{os.getenv('AZURE_PREFIX','kkbox/raw')}"

    # TRAIN
    snowflake_exec(f"""
    CREATE OR REPLACE TABLE {SF_DB}.{SF_RAW}.KKBOX_TRAIN (
      MSNO STRING, IS_CHURN INT
    )
    """)
    snowflake_exec(f"""
    COPY INTO {SF_DB}.{SF_RAW}.KKBOX_TRAIN (MSNO, IS_CHURN)
    FROM (
      SELECT $1:msno::string, $1:is_churn::int
      FROM '{base}/train.parquet' (FILE_FORMAT=>PARQUET_FF)
    )
    """)

    # MEMBERS
    snowflake_exec(f"""
    CREATE OR REPLACE TABLE {SF_DB}.{SF_RAW}.KKBOX_MEMBERS (
      MSNO STRING, CITY INT, BD INT, GENDER STRING,
      REGISTERED_VIA INT, REGISTRATION_INIT_TIME DATE
    )
    """)
    snowflake_exec(f"""
    COPY INTO {SF_DB}.{SF_RAW}.KKBOX_MEMBERS (MSNO, CITY, BD, GENDER, REGISTERED_VIA, REGISTRATION_INIT_TIME)
    FROM (
      SELECT
        $1:msno::string,
        $1:city::int, $1:bd::int, $1:gender::string,
        $1:registered_via::int, $1:registration_init_time::date
      FROM '{base}/members.parquet' (FILE_FORMAT=>PARQUET_FF)
    )
    """)

    # TRANSACTIONS
    snowflake_exec(f"""
    CREATE OR REPLACE TABLE {SF_DB}.{SF_RAW}.KKBOX_TRANSACTIONS (
      MSNO STRING, PAYMENT_METHOD_ID INT, PAYMENT_PLAN_DAYS INT,
      PLAN_LIST_PRICE FLOAT, ACTUAL_AMOUNT_PAID FLOAT,
      IS_AUTO_RENEW INT, IS_CANCEL INT,
      TRANSACTION_DATE DATE, MEMBERSHIP_EXPIRE_DATE DATE
    )
    """)
    snowflake_exec(f"""
    COPY INTO {SF_DB}.{SF_RAW}.KKBOX_TRANSACTIONS (
      MSNO, PAYMENT_METHOD_ID, PAYMENT_PLAN_DAYS,
      PLAN_LIST_PRICE, ACTUAL_AMOUNT_PAID,
      IS_AUTO_RENEW, IS_CANCEL,
      TRANSACTION_DATE, MEMBERSHIP_EXPIRE_DATE
    )
    FROM (
      SELECT
        $1:msno::string, $1:payment_method_id::int, $1:payment_plan_days::int,
        $1:plan_list_price::float, $1:actual_amount_paid::float,
        $1:is_auto_renew::int, $1:is_cancel::int,
        $1:transaction_date::date, $1:membership_expire_date::date
      FROM '{base}/transactions.parquet' (FILE_FORMAT=>PARQUET_FF)
    )
    """)

    # USER_LOGS
    snowflake_exec(f"""
    CREATE OR REPLACE TABLE {SF_DB}.{SF_RAW}.KKBOX_USER_LOGS (
      MSNO STRING, "DATE" DATE,
      NUM_25 INT, NUM_50 INT, NUM_75 INT, NUM_985 INT, NUM_100 INT, NUM_UNQ INT,
      TOTAL_SECS FLOAT
    )
    """)
    snowflake_exec(f"""
    COPY INTO {SF_DB}.{SF_RAW}.KKBOX_USER_LOGS (
      MSNO, "DATE", NUM_25, NUM_50, NUM_75, NUM_985, NUM_100, NUM_UNQ, TOTAL_SECS
    )
    FROM (
      SELECT
        $1:msno::string, $1:date::date,
        $1:num_25::int, $1:num_50::int, $1:num_75::int, $1:num_985::int, $1:num_100::int, $1:num_unq::int,
        $1:total_secs::float
      FROM '{base}/user_logs.parquet' (FILE_FORMAT=>PARQUET_FF)
    )
    """)



def main():
    print("== KKBOX → Azure → Snowflake RAW ==")
    download()
    mapping = {
        "train":        ("train*.csv", {"is_churn":"Int64"}, {}),
        "members":      ("members*.csv", {}, {"registration_init_time":"%Y%m%d"}),
        "transactions": ("transactions*.csv", {}, {"transaction_date":"%Y%m%d","membership_expire_date":"%Y%m%d"}),
        "user_logs":    ("user_logs*.csv", {}, {"date":"%Y%m%d"}),
    }
    for name, (pattern, dtypes, pdates) in mapping.items():
        csv = pick(pattern)
        out = PARQ_DIR / f"{name}.parquet"
        n = csv_to_parquet(csv, out, parse_dates=pdates, dtypes=dtypes)
        upload_blob(out, f"{name}.parquet")
        print(f"[AZURE] {name}: {n:,} lignes → {AZ_PREFIX}/{name}.parquet")

    create_raw_and_stage()
    if AZURE_SAS_TOKEN and AZURE_ACCOUNT:
        copy_into()
        print("Snowflake COPY INTO : OK")
    else:
        print("STAGE non créé (SAS manquant) — étape Snowflake à faire plus tard.")

if __name__ == "__main__":
    main()
