import os, json, joblib
from datetime import datetime, timezone
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import snowflake.connector as sf

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Azure upload
from azure.storage.blob import BlobServiceClient

load_dotenv()

# --- ENV
ACCOUNT   = os.getenv("SNOWFLAKE_ACCOUNT")
USER      = os.getenv("SNOWFLAKE_USER")
PASSWORD  = os.getenv("SNOWFLAKE_PASSWORD")
ROLE      = os.getenv("SNOWFLAKE_ROLE","SYSADMIN")
WAREHOUSE = os.getenv("SNOWFLAKE_WAREHOUSE","REV_WH")
DB        = os.getenv("SNOWFLAKE_DATABASE","REVGUARD")
SC_MARTS  = "MARTS"

AZ_CS     = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZ_CONT   = os.getenv("AZURE_CONTAINER","revguard-raw")
MODEL_PREFIX = os.getenv("AZURE_MODEL_PREFIX","models")

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
MODEL_NAME = f"churn_xgb_{ts}"

def azure_upload(local_path: str, dest_name: str):
    bsc = BlobServiceClient.from_connection_string(AZ_CS)
    cont = bsc.get_container_client(AZ_CONT)
    try: cont.create_container()
    except Exception: pass
    blob = cont.get_blob_client(f"{MODEL_PREFIX}/{dest_name}")
    with open(local_path, "rb") as f:
        blob.upload_blob(f, overwrite=True)
    return f"{MODEL_PREFIX}/{dest_name}"

def snowflake_conn():
    return sf.connect(
        account=ACCOUNT, user=USER, password=PASSWORD,
        role=ROLE, warehouse=WAREHOUSE, database=DB, schema=SC_MARTS
    )

# --- 1) Charger les données (en laissant l’agrégat dans Snowflake)
q = f"""
SELECT
  churn,
  city, bd, gender, registered_via,
  last_auto_renew, last_cancel, avg_paid_alltime,
  total_secs_30d, unq_tracks_30d,
  DATEDIFF('day', last_tx_date, CURRENT_DATE()) AS days_since_tx,
  DATEDIFF('day', CURRENT_DATE(), last_expiry)   AS days_to_expiry
FROM {DB}.{SC_MARTS}.TRAINSET
WHERE total_secs_30d IS NOT NULL
"""

print("[INFO] Querying TRAINSET …")
with snowflake_conn() as conn:
    df = pd.read_sql(q, conn)

print("[INFO] Loaded rows, cols =", df.shape)

# (Option) sous-échantillonnage si mémoire limitée
MAX_ROWS = int(os.getenv("TRAIN_MAX_ROWS", "300000"))
if len(df) > MAX_ROWS:
    df = df.sample(n=MAX_ROWS, random_state=42).reset_index(drop=True)
    print(f"[INFO] Downsample to {len(df):,} rows")

# --- 2) Features / cible
y = df["churn"].astype(int)
X = df.drop(columns=["churn"])

num_cols = ["bd", "last_auto_renew", "last_cancel", "avg_paid_alltime",
            "total_secs_30d", "unq_tracks_30d", "days_since_tx", "days_to_expiry", "city"]
cat_cols = ["gender", "registered_via"]

# robustifier si certaines colonnes manquent
num_cols = [c for c in num_cols if c in X.columns]
cat_cols = [c for c in cat_cols if c in X.columns]

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_cols),
    ],
    remainder="drop"
)

clf = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=4,
    tree_method="hist",
)

pipe = Pipeline([
    ("prep", preprocess),
    ("xgb", clf),
])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("[INFO] Training …")
pipe.fit(X_train, y_train)

print("[INFO] Evaluating …")
p_val = pipe.predict_proba(X_val)[:,1]
metrics = {
    "roc_auc": float(roc_auc_score(y_val, p_val)),
    "pr_auc":  float(average_precision_score(y_val, p_val)),
    "n_val":   int(len(y_val)),
    "n_train": int(len(y_train)),
    "ts": ts,
    "features_num": num_cols,
    "features_cat": cat_cols,
}
print("[METRICS]", metrics)

# --- 3) Sauvegarde locale
os.makedirs("models", exist_ok=True)
model_path = f"models/{MODEL_NAME}.pkl"
metrics_path = f"models/{MODEL_NAME}_metrics.json"

joblib.dump(pipe, model_path)
with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(f"[LOCAL] Saved {model_path}")
print(f"[LOCAL] Saved {metrics_path}")

# --- 4) Upload Azure (privé)
if AZ_CS:
    up1 = azure_upload(model_path, os.path.basename(model_path))
    up2 = azure_upload(metrics_path, os.path.basename(metrics_path))
    print(f"[AZURE] Uploaded: {up1}")
    print(f"[AZURE] Uploaded: {up2}")
else:
    print("[WARN] AZURE_STORAGE_CONNECTION_STRING not set — skip Azure upload.")
