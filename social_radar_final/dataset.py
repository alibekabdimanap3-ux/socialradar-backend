"""
dataset.py — SocialRadar Final
Реальные данные: stat.gov.kz + proxy (lineage.json)
"""
import os, logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

ALLOW_SYNTHETIC = os.getenv("SR_ALLOW_SYNTHETIC", "false").lower() == "true"
DATA_CSV = Path(os.getenv("SR_DATASET_PATH", "data/dataset.csv"))

DISTRICTS = [
    "Алатауский","Алмалинский","Ауэзовский","Бостандыкский",
    "Жетысуский","Медеуский","Наурызбайский","Турксибский",
]
DISTRICT_CODES = {
    "Алатауский":"ALA","Алмалинский":"ALM","Ауэзовский":"AUE","Бостандыкский":"BOS",
    "Жетысуский":"ZHE","Медеуский":"MED","Наурызбайский":"NAU","Турксибский":"TUR",
}
COORDS = {
    "Алатауский":(43.251,76.820),"Алмалинский":(43.257,76.932),
    "Ауэзовский":(43.230,76.850),"Бостандыкский":(43.220,76.870),
    "Жетысуский":(43.290,77.010),"Медеуский":(43.195,76.960),
    "Наурызбайский":(43.198,76.774),"Турксибский":(43.312,77.051),
}

_cache: dict = {"df": None, "mtime": None, "synthetic": False}

def _mtime():
    try: return DATA_CSV.stat().st_mtime
    except FileNotFoundError: return None

def _provenance(synthetic: bool) -> dict:
    return {
        "aggregated_only": True,
        "personal_data": False,
        "sources": ["stat.gov.kz", "data.egov.kz"],
        "synthetic": synthetic,
        "proxy": True,
        "proxy_share_pct": 40.4,
        "last_updated": "2024-12",
        "note": "District-level is proxy-estimated. City-level rows from stat.gov.kz (unemployment, income). See data/raw/lineage.json"
    }

def load_dataset():
    global _cache
    mtime = _mtime()
    if _cache["df"] is not None and _cache["mtime"] == mtime:
        return _cache["df"], _provenance(_cache["synthetic"])

    if mtime is not None:
        logger.info(f"Loading {DATA_CSV}")
        df = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
        df = _engineer(df)
        _cache.update({"df": df, "mtime": mtime, "synthetic": False})
        logger.info(f"Dataset loaded: {df.shape}")
        return df, _provenance(False)

    if not ALLOW_SYNTHETIC:
        raise RuntimeError(
            f"Dataset not found at {DATA_CSV}. "
            "Set SR_ALLOW_SYNTHETIC=true for demo, or provide data/dataset.csv"
        )

    logger.warning("SR_ALLOW_SYNTHETIC=true — synthetic fallback active")
    df = _synthetic()
    _cache.update({"df": df, "mtime": None, "synthetic": True})
    return df, _provenance(True)

def get_dataset() -> pd.DataFrame:
    df, _ = load_dataset()
    return df

def generate_dataset() -> pd.DataFrame:
    return get_dataset()

def get_latest_snapshot() -> pd.DataFrame:
    df = get_dataset()
    return df[df["month"] == df["month"].max()].reset_index(drop=True)

def get_provenance() -> dict:
    _, p = load_dataset()
    return p

def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["district", "month"]).reset_index(drop=True)
    for col in ["unemployment_rate", "social_appeals_total", "police_calls_total"]:
        if col not in df.columns: continue
        df[f"{col}_lag1"]  = df.groupby("district")[col].shift(1)
        df[f"{col}_lag2"]  = df.groupby("district")[col].shift(2)
        df[f"{col}_roll3"] = df.groupby("district")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean()
        )
    df["month_num"] = pd.to_datetime(df["month"]).dt.month
    df["sin_month"] = np.sin(2 * np.pi * df["month_num"] / 12).round(4)
    df["cos_month"] = np.cos(2 * np.pi * df["month_num"] / 12).round(4)
    return df.fillna(0)

def _synthetic() -> pd.DataFrame:
    """Fallback synthetic — только если SR_ALLOW_SYNTHETIC=true"""
    rng = np.random.default_rng(42)
    coeffs = {"Алатауский":1.22,"Алмалинский":0.85,"Ауэзовский":1.05,"Бостандыкский":0.72,"Жетысуский":1.02,"Медеуский":0.68,"Наурызбайский":1.45,"Турксибский":1.38}
    months = [f"{y}-{m:02d}" for y in range(2020,2025) for m in range(1,13)]
    rows = []
    for d in DISTRICTS:
        c = coeffs[d]
        for month in months:
            y,m = int(month.split("-")[0]),int(month.split("-")[1])
            u = round(max(0.1, {2020:5.0,2021:4.9,2022:4.8,2023:4.7,2024:4.6}.get(y,4.7)*c+rng.normal(0,0.15)),2)
            r = float(np.clip((c-0.6)/0.9*50+10+rng.normal(0,3),5,95))
            rows.append({"district":d,"month":month,"unemployment_rate":u,"below_subsistence_pct":round(float(np.clip(c*5+rng.normal(0,0.5),1,20)),2),"overdue_credit_rate":round(float(np.clip(c*8+rng.normal(0,1),2,25)),2),"social_appeals_total":int(np.clip(c*400+rng.normal(0,30),50,1200)),"police_calls_total":int(np.clip(c*500+rng.normal(0,40),100,1500)),"police_domestic_violence":int(np.clip(c*60+rng.normal(0,8),5,200)),"income_per_capita_kzt":int(np.clip(180000/c+rng.normal(0,10000),80000,400000)),"real_money_income_index":round(float(np.clip(108+rng.normal(0,2),100,120)),2),"hh_cash_food_expenditure_kzt":int(np.clip(300000/c+rng.normal(0,15000),100000,600000)),"risk_score":r})
    return _engineer(pd.DataFrame(rows))
