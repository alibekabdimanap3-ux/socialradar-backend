"""
main.py — SocialRadar Final Backend
Реальные данные stat.gov.kz + Танжарықтың ML bundle (R2=0.852)
"""
import os, logging
from typing import Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

from dataset import DISTRICTS, DISTRICT_CODES, COORDS, get_latest_snapshot, get_dataset, get_provenance, load_dataset
from ml_model import get_model, _risk_level
from audit import add_decision, load_audit

app = FastAPI(
    title="SocialRadar API",
    description="AI early warning system — Almaty. R2=0.852, human-in-the-loop, open data only.",
    version="3.1.0",
)

# CORS
_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:4173,http://127.0.0.1:3000")
app.add_middleware(CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",")],
    allow_credentials=False, allow_methods=["GET","POST","OPTIONS"], allow_headers=["Content-Type"])

@app.middleware("http")
async def sec_headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    return r

@app.exception_handler(RuntimeError)
async def runtime_err(request, exc):
    return JSONResponse(503, {"detail": str(exc), "hint": "Check SR_ALLOW_SYNTHETIC / SR_TRAIN_ON_STARTUP"})

@app.on_event("startup")
async def startup():
    logger.info("SocialRadar Final starting...")
    try:
        df, prov = load_dataset()
        logger.info(f"Dataset: {len(df)} rows synthetic={prov['synthetic']} proxy_share={prov['proxy_share_pct']}%")
    except RuntimeError as e:
        logger.error(f"Dataset: {e}")
    try:
        m = get_model()
        logger.info(f"Model: {m._format}, features={len(m._feature_cols)}")
    except RuntimeError as e:
        logger.error(f"Model: {e}")


# Schemas
class DecisionRequest(BaseModel):
    district: str
    action: str = Field(..., description="approve | escalate | reject")
    operator: str = Field(..., max_length=50, description="Role/ID only, no personal names")
    comment: Optional[str] = Field("", max_length=200, description="No PII in comments")
    risk_score: Optional[float] = 0

class PredictRequest(BaseModel):
    district: str
    social_appeals: float
    credit_delays: float
    police_calls: float
    unemployment_pct: float
    egov_complaints: float
    domestic_violence: float

class ForecastRequest(BaseModel):
    district: str
    months_ahead: Optional[int] = 4


def _vd(name: str):
    if name not in DISTRICTS:
        raise HTTPException(404, f"District '{name}' not found. Valid: {DISTRICTS}")


@app.get("/healthz")
def healthz(): return {"status":"ok"}

@app.get("/readyz")
def readyz():
    errs = []
    try: load_dataset()
    except RuntimeError as e: errs.append(str(e))
    try: get_model()
    except RuntimeError as e: errs.append(str(e))
    if errs: return JSONResponse(503, {"status":"not ready","errors":errs})
    return {"status":"ready"}

@app.get("/")
def root(): return {"project":"SocialRadar","version":"3.1.0","status":"running","docs":"/docs","model_r2":0.852}


@app.get("/api/districts")
def get_districts():
    model = get_model()
    snap = get_latest_snapshot()
    prov = get_provenance()
    results = []
    for _, row in snap.iterrows():
        features = {f: float(row.get(f, 0)) for f in model._feature_cols}
        pred = model.predict_risk(features)
        lat, lng = COORDS.get(row["district"], (43.238, 76.889))
        results.append({
            "district":   row["district"],
            "code":       DISTRICT_CODES.get(row["district"], "???"),
            "risk_score": pred["risk_score"],
            "risk_level": pred["risk_level"],
            "is_anomaly": pred["is_anomaly"],
            "top_factor": pred["contributions"][0]["label"] if pred["contributions"] else "",
            "lat": lat, "lng": lng,
        })
    results.sort(key=lambda x: x["risk_score"], reverse=True)
    critical = [r for r in results if r["risk_level"] == "Критический"]
    high     = [r for r in results if r["risk_level"] == "Высокий"]
    return {
        "districts": results,
        "alerts": {
            "critical_count": len(critical),
            "high_count":     len(high),
            "critical":       [r["district"] for r in critical],
            "message":        f"🚨 {len(critical)} критических: {', '.join([r['district'] for r in critical])} — немедленные меры" if critical else "✅ Критических алертов нет",
        },
        "summary": {
            "avg_risk":      round(float(np.mean([r["risk_score"] for r in results])), 1),
            "max_risk":      max(r["risk_score"] for r in results),
            "anomaly_count": sum(1 for r in results if r["is_anomaly"]),
        },
        "data_provenance": prov,
    }


@app.get("/api/district/{district_name}")
def get_district(district_name: str):
    _vd(district_name)
    model = get_model()
    df = get_dataset()
    prov = get_provenance()
    ddf = df[df["district"] == district_name]
    latest = ddf[ddf["month"] == ddf["month"].max()].iloc[0]
    features = {f: float(latest.get(f, 0)) for f in model._feature_cols}
    pred = model.predict_risk(features)
    forecast = model.forecast(district_name, 4)
    briefing = model.generate_briefing(district_name, pred["risk_score"], pred["contributions"], forecast)
    history = [{"month": r["month"], "risk_score": round(float(r["risk_score"]),1)} for _, r in ddf.sort_values("month").iterrows()]
    return {
        "district": district_name,
        "current": {"month": latest["month"], "risk_score": pred["risk_score"], "risk_level": pred["risk_level"], "is_anomaly": pred["is_anomaly"]},
        "explainability": pred["contributions"],
        "explanation_method": pred["explanation_method"],
        "history": history,
        "forecast": forecast,
        "briefing": briefing,
        "data_provenance": prov,
    }


@app.get("/api/case/{district_name}")
def get_case(district_name: str):
    _vd(district_name)
    model = get_model()
    df = get_dataset()
    prov = get_provenance()
    ddf = df[df["district"] == district_name]
    latest = ddf[ddf["month"] == ddf["month"].max()].iloc[0]
    features = {f: float(latest.get(f, 0)) for f in model._feature_cols}
    pred = model.predict_risk(features)
    forecast = model.forecast(district_name, 4)
    briefing = model.generate_briefing(district_name, pred["risk_score"], pred["contributions"], forecast)
    audit = [a for a in load_audit() if a["district"] == district_name][-5:]

    snap = get_latest_snapshot()
    similar = []
    for _, row in snap.iterrows():
        if row["district"] == district_name: continue
        f2 = {f: float(row.get(f,0)) for f in model._feature_cols}
        p2 = model.predict_risk(f2)
        diff = abs(p2["risk_score"] - pred["risk_score"])
        if diff < 15:
            similar.append({"district":row["district"],"risk_score":p2["risk_score"],"risk_level":p2["risk_level"],"similarity":round(100-diff*2,1)})
    similar = sorted(similar, key=lambda x: x["similarity"], reverse=True)[:3]

    top_feats = [c["feature"] for c in pred["contributions"][:3]]
    recs = []
    if any(f in top_feats for f in ["unemployment_rate","unemployment_rate_lag1","unemployment_rate_roll3"]):
        recs.append({"priority":"HIGH","action":"Активировать программу занятости «Еңбек»","expected":"Снижение безработицы на 2-3% за 3 месяца"})
    if any(f in top_feats for f in ["social_appeals_total","social_appeals_total_lag1"]):
        recs.append({"priority":"HIGH","action":"Направить выездную бригаду соцзащиты","expected":"Охват 500+ домохозяйств"})
    if any(f in top_feats for f in ["police_calls_total","police_calls_total_lag1"]):
        recs.append({"priority":"MEDIUM","action":"Усилить патрулирование","expected":"Снижение инцидентов на 15%"})
    if not recs:
        recs.append({"priority":"LOW","action":"Плановый мониторинг","expected":"Поддержание уровня"})

    return {
        "case_id":            f"CASE-{district_name[:3].upper()}-2024",
        "district":           district_name,
        "status":             "ТРЕБУЕТ РЕШЕНИЯ" if pred["risk_score"] >= 55 else "МОНИТОРИНГ",
        "risk_score":         pred["risk_score"],
        "risk_level":         pred["risk_level"],
        "is_anomaly":         pred["is_anomaly"],
        "explanation_method": pred["explanation_method"],
        "briefing":           briefing,
        "top_factors":        pred["contributions"][:5],
        "forecast":           forecast,
        "recommendations":    recs,
        "similar_cases":      similar,
        "audit_trail":        audit,
        "actions_available":  ["approve","escalate","reject"],
        "disclaimer":         "AI рекомендует — финальное решение за оператором",
        "data_provenance":    prov,
    }


@app.post("/api/decision")
def decision(req: DecisionRequest):
    _vd(req.district)
    if req.action not in ["approve","escalate","reject"]:
        raise HTTPException(400, "action: approve | escalate | reject")
    record = add_decision(req.district, req.action, req.operator, req.comment or "", req.risk_score or 0)
    msgs = {"approve":"✅ Меры одобрены","escalate":"🔶 Эскалировано","reject":"❌ Отклонено"}
    return {"success":True,"message":msgs[req.action],"record":record}


@app.get("/api/audit")
def audit(district: Optional[str] = None):
    records = load_audit()
    if district:
        _vd(district)
        records = [r for r in records if r["district"] == district]
    return {"total":len(records),"records":list(reversed(records))[:50]}


@app.get("/api/trends")
def trends():
    df = get_dataset()
    prov = get_provenance()
    result = {}
    for d in DISTRICTS:
        ddf = df[df["district"]==d].sort_values("month")
        result[d] = [{"month":r["month"],"risk_score":round(float(r["risk_score"]),1)} for _,r in ddf.iterrows()]
    return {"trends":result,"districts":DISTRICTS,"data_provenance":prov}


@app.post("/api/predict")
def predict(req: PredictRequest):
    _vd(req.district)
    model = get_model()
    base = {f:0 for f in model._feature_cols}
    base.update({"social_appeals_total":req.social_appeals,"overdue_credit_rate":req.credit_delays,"police_calls_total":req.police_calls,"unemployment_rate":req.unemployment_pct,"egov_complaints":req.egov_complaints,"police_domestic_violence":req.domestic_violence})
    pred = model.predict_risk(base)
    forecast = model.forecast(req.district, 4)
    return {"district":req.district,"risk_score":pred["risk_score"],"risk_level":pred["risk_level"],"is_anomaly":pred["is_anomaly"],"explanation_method":pred["explanation_method"],"explainability":pred["contributions"],"forecast":forecast,"briefing":model.generate_briefing(req.district,pred["risk_score"],pred["contributions"],forecast)}


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    _vd(req.district)
    model = get_model()
    return {"district":req.district,"forecast":model.forecast(req.district, req.months_ahead or 4)}


@app.get("/api/dataset")
def dataset():
    df = get_dataset()
    prov = get_provenance()
    return {"data":df.to_dict(orient="records"),"total":len(df),"data_provenance":prov}
