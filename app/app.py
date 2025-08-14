import os
import pandas as pd
import streamlit as st
import snowflake.connector
from dotenv import load_dotenv

st.set_page_config(page_title="RevGuard — Churn B2B", layout="wide")
load_dotenv()

# secrets/env
ACCOUNT   = os.getenv("SNOWFLAKE_ACCOUNT")
USER      = os.getenv("SNOWFLAKE_USER")
PASSWORD  = os.getenv("SNOWFLAKE_PASSWORD")
ROLE      = os.getenv("SNOWFLAKE_ROLE","SYSADMIN")
WAREHOUSE = os.getenv("SNOWFLAKE_WAREHOUSE","REV_WH")
DB        = os.getenv("SNOWFLAKE_DATABASE","REVGUARD")
SC_MARTS  = "MARTS"

st.title("RevGuard — Churn & Upsell B2B")
st.caption("Snowflake + dbt + Azure + Streamlit")

def conn():
    return snowflake.connector.connect(
        account=ACCOUNT, user=USER, password=PASSWORD,
        role=ROLE, warehouse=WAREHOUSE, database=DB, schema=SC_MARTS
    )

@st.cache_data(ttl=300)
def load_trainset():
    with conn() as c:
        q = f"SELECT * FROM {DB}.{SC_MARTS}.TRAINSET LIMIT 5000"
        return pd.read_sql(q, c)

try:
    df = load_trainset()
    st.success(f"{len(df):,} lignes chargées depuis MARTS.TRAINSET")
    st.dataframe(df.head(50), use_container_width=True)
except Exception as e:
    st.error(f"Impossible de charger MARTS.TRAINSET : {e}")
    st.info("Assurez-vous d'avoir exécuté `dbt build` et que les secrets Snowflake sont présents.")
