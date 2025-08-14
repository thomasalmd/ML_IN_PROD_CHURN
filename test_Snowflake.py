import os
from dotenv import load_dotenv
import snowflake.connector as sf

load_dotenv()  # charge .env

acct = os.getenv("SNOWFLAKE_ACCOUNT")
if not acct:
    raise SystemExit("SNOWFLAKE_ACCOUNT manquant. Vérifie ton .env et le chargement dans la session PowerShell.")

print("ACCOUNT =", acct)

conn = sf.connect(
    account=acct,
    user=os.getenv("SNOWFLAKE_USER"),
    password=os.getenv("SNOWFLAKE_PASSWORD"),
    role=os.getenv("SNOWFLAKE_ROLE", "SYSADMIN"),
    warehouse=os.getenv("SNOWFLAKE_WAREHOUSE", "REV_WH"),
    database=os.getenv("SNOWFLAKE_DATABASE", "REVGUARD"),
    schema=os.getenv("SNOWFLAKE_SCHEMA_RAW", "RAW"),
)
cur = conn.cursor()
print(cur.execute("select current_account(), current_region(), current_role(), current_warehouse()").fetchone())
conn.close()
