"""
main.py — SocialRadar FastAPI Backend v2.0
Этап 2: SHAP + Case File + Human-in-the-loop + Audit Trail
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np

from dataset import generate_dataset, get_latest_snapshot, DISTRICTS, DISTRICT_CODES
from ml_model import get_model, FEATURE_COLS, FEATURE_LABELS, _risk_level
from audit import add_decision, load_audit

app = FastAPI(
    title="SocialRadar API v2.0",
    description="AI-система раннего выявления социальных очагов — Алматы | Этап 2",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    district: str
    social_appeals: float
    credit_delays: float
    police_calls: float
    unemployment_pct: float
    egov_complaints: float
    domestic_violence: float

class DecisionRequest(BaseModel):
    district: str
    action: str        # approve | escalate | reject
    operator: str
    comment: Optional[str] = ""
    risk_score: Optional[float] = 0

class ForecastRequest(BaseModel):
    district: str
    months_ahead: Optional[int] = 4


# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    print("🚀 SocialRadar v2.0: обучаем ML модель...")
    get_model()
    print("✅ Модель готова")


# ── ROOT ──────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "project": "SocialRadar",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
        "features": [
            "ML Risk Scoring",
            "SHAP Explainability",
            "Case File",
            "Human-in-the-loop",
            "Audit Trail",
        ]
    }


# ── 1. DISTRICTS — главный эндпоинт ──────────────────────────────────────────
@app.get("/api/districts")
def get_districts():
    model = get_model()
    df = get_latest_snapshot()
    results = []

    for _, row in df.iterrows():
        features = {f: row[f] for f in FEATURE_COLS if f in row.index}
        prediction = model.predict_risk(features)

        results.append({
            "district":   row["district"],
            "code":       row["district_code"],
            "risk_score": prediction["risk_score"],
            "risk_level": prediction["risk_level"],
            "is_anomaly": prediction["is_anomaly"],
            "top_factor": prediction["contributions"][0]["label"] if prediction["contributions"] else "",
            "lat":        _district_coords(row["district"])[0],
            "lng":        _district_coords(row["district"])[1],
        })

    results.sort(key=lambda x: x["risk_score"], reverse=True)
    critical = [r for r in results if r["risk_level"] == "Критический"]
    high =     [r for r in results if r["risk_level"] == "Высокий"]

    return {
        "districts": results,
        "alerts": {
            "critical_count": len(critical),
            "high_count":     len(high),
            "critical":       [r["district"] for r in critical],
            "message":        f"🚨 {len(critical)} критических алертов: {', '.join([r['district'] for r in critical])} — немедленные меры" if critical else "✅ Критических алертов нет",
        },
        "summary": {
            "avg_risk":      round(np.mean([r["risk_score"] for r in results]), 1),
            "max_risk":      max(r["risk_score"] for r in results),
            "anomaly_count": sum(1 for r in results if r["is_anomaly"]),
        }
    }


# ── 2. DISTRICT DETAIL ────────────────────────────────────────────────────────
@app.get("/api/district/{district_name}")
def get_district_detail(district_name: str):
    model = get_model()
    df = generate_dataset()
    district_df = df[df["district"] == district_name]

    if district_df.empty:
        raise HTTPException(status_code=404, detail=f"Район '{district_name}' не найден")

    latest = district_df[district_df["month"] == district_df["month"].max()].iloc[0]
    features = {f: latest[f] for f in FEATURE_COLS if f in latest.index}
    prediction = model.predict_risk(features)
    forecast = model.forecast(district_name, months_ahead=4)
    briefing = model.generate_briefing(
        district_name, prediction["risk_score"],
        prediction["contributions"], forecast
    )

    history = [
        {"month": row["month"], "risk_score": int(row["risk_score"])}
        for _, row in district_df.sort_values("month").iterrows()
    ]

    # Pending decisions count
    audit = load_audit()
    pending = [a for a in audit if a["district"] == district_name and a["action"] == "escalate"]

    return {
        "district":       district_name,
        "current": {
            "month":      latest["month"],
            "risk_score": prediction["risk_score"],
            "risk_level": prediction["risk_level"],
            "is_anomaly": prediction["is_anomaly"],
        },
        "features":        {FEATURE_LABELS.get(f, f): float(latest.get(f, 0)) for f in FEATURE_COLS if f in latest.index},
        "explainability":  prediction["contributions"][:8],
        "history":         history,
        "forecast":        forecast,
        "briefing":        briefing,
        "pending_actions": len(pending),
    }


# ── 3. CASE FILE — Human-in-the-loop ─────────────────────────────────────────
@app.get("/api/case/{district_name}")
def get_case_file(district_name: str):
    """
    Case File — полный анализ для принятия решения оператором.
    Алихан: показывай на экране Case File с кнопками Approve/Escalate/Reject
    """
    model = get_model()
    df = generate_dataset()
    district_df = df[df["district"] == district_name]

    if district_df.empty:
        raise HTTPException(status_code=404, detail=f"Район не найден")

    latest = district_df[district_df["month"] == district_df["month"].max()].iloc[0]
    features = {f: latest[f] for f in FEATURE_COLS if f in latest.index}
    prediction = model.predict_risk(features)
    forecast = model.forecast(district_name, 4)
    briefing = model.generate_briefing(
        district_name, prediction["risk_score"],
        prediction["contributions"], forecast
    )

    # Похожие кейсы из других районов
    similar = _find_similar_cases(district_name, prediction["risk_score"])

    # Rule-based рекомендации
    recommendations = _generate_recommendations(
        district_name, prediction["risk_score"],
        prediction["risk_level"], prediction["contributions"]
    )

    # История решений по этому району
    audit = load_audit()
    district_audit = [a for a in audit if a["district"] == district_name][-5:]

    return {
        "case_id":        f"CASE-{district_name[:3].upper()}-2024",
        "district":       district_name,
        "status":         "ТРЕБУЕТ РЕШЕНИЯ" if prediction["risk_score"] >= 55 else "МОНИТОРИНГ",
        "risk_score":     prediction["risk_score"],
        "risk_level":     prediction["risk_level"],
        "is_anomaly":     prediction["is_anomaly"],
        "briefing":       briefing,
        "top_factors":    prediction["contributions"][:5],
        "forecast":       forecast,
        "recommendations": recommendations,
        "similar_cases":  similar,
        "audit_trail":    district_audit,
        "actions_available": ["approve", "escalate", "reject"],
        "disclaimer":     "AI рекомендует — финальное решение за оператором",
    }


# ── 4. HUMAN DECISION — approve/escalate/reject ───────────────────────────────
@app.post("/api/decision")
def make_decision(req: DecisionRequest):
    """
    Оператор принимает решение. Логируется в audit trail.
    Алихан: вызывай при нажатии кнопок Approve/Escalate/Reject
    """
    if req.action not in ["approve", "escalate", "reject"]:
        raise HTTPException(status_code=400, detail="action должен быть: approve | escalate | reject")

    record = add_decision(
        district=req.district,
        action=req.action,
        operator=req.operator,
        comment=req.comment or "",
        risk_score=req.risk_score,
    )

    messages = {
        "approve":  "✅ Меры одобрены и переданы в исполнение",
        "escalate": "🔶 Кейс эскалирован на вышестоящий уровень",
        "reject":   "❌ Рекомендация отклонена оператором",
    }

    return {
        "success":  True,
        "message":  messages[req.action],
        "record":   record,
    }


# ── 5. AUDIT TRAIL ────────────────────────────────────────────────────────────
@app.get("/api/audit")
def get_audit(district: Optional[str] = None):
    """История всех решений операторов."""
    records = load_audit()
    if district:
        records = [r for r in records if r["district"] == district]
    return {
        "total":   len(records),
        "records": list(reversed(records))[:50],
    }


# ── 6. TRENDS ─────────────────────────────────────────────────────────────────
@app.get("/api/trends")
def get_trends():
    df = generate_dataset()
    result = {}
    for district in DISTRICTS:
        d_df = df[df["district"] == district].sort_values("month")
        result[district] = [
            {"month": row["month"], "risk_score": int(row["risk_score"])}
            for _, row in d_df.iterrows()
        ]
    return {"trends": result, "districts": DISTRICTS}


# ── 7. PREDICT ────────────────────────────────────────────────────────────────
@app.post("/api/predict")
def predict(req: PredictRequest):
    model = get_model()
    features = {
        "social_appeals_total":     req.social_appeals,
        "overdue_credit_rate":      req.credit_delays,
        "police_calls_total":       req.police_calls,
        "unemployment_rate":        req.unemployment_pct,
        "egov_complaints":          0,
        "police_domestic_violence": req.domestic_violence,
    }
    # Fill missing features with zeros
    all_features = {f: 0 for f in model._feature_cols}
    all_features.update(features)

    prediction = model.predict_risk(all_features)
    forecast = model.forecast(req.district, 4)
    briefing = model.generate_briefing(
        req.district, prediction["risk_score"],
        prediction["contributions"], forecast
    )
    return {
        "district":       req.district,
        "risk_score":     prediction["risk_score"],
        "risk_level":     prediction["risk_level"],
        "is_anomaly":     prediction["is_anomaly"],
        "explainability": prediction["contributions"],
        "forecast":       forecast,
        "briefing":       briefing,
    }


# ── 8. FORECAST ───────────────────────────────────────────────────────────────
@app.post("/api/forecast")
def forecast_district(req: ForecastRequest):
    model = get_model()
    forecast = model.forecast(req.district, req.months_ahead)
    if not forecast:
        raise HTTPException(status_code=404, detail="Район не найден")
    return {"district": req.district, "forecast": forecast}


# ── 9. DATASET ────────────────────────────────────────────────────────────────
@app.get("/api/dataset")
def get_dataset():
    df = generate_dataset()
    return {"data": df.to_dict(orient="records"), "total": len(df)}


# ── HELPERS ───────────────────────────────────────────────────────────────────
def _district_coords(district: str) -> tuple:
    coords = {
        "Наурызбайский": (43.198, 76.774),
        "Турксибский":   (43.312, 77.051),
        "Арычный":       (43.275, 76.895),
        "Алатауский":    (43.251, 76.820),
        "Жетысуский":    (43.290, 77.010),
        "Алмалинский":   (43.257, 76.932),
        "Бостандыкский": (43.220, 76.870),
        "Медеуский":     (43.195, 76.960),
    }
    return coords.get(district, (43.238, 76.889))


def _find_similar_cases(district: str, risk_score: float) -> list:
    """Находит похожие районы по уровню риска."""
    model = get_model()
    df = get_latest_snapshot()
    similar = []

    for _, row in df.iterrows():
        if row["district"] == district:
            continue
        features = {f: row[f] for f in FEATURE_COLS if f in row.index}
        pred = model.predict_risk(features)
        diff = abs(pred["risk_score"] - risk_score)
        if diff < 15:
            similar.append({
                "district":   row["district"],
                "risk_score": pred["risk_score"],
                "risk_level": pred["risk_level"],
                "similarity": round(100 - diff * 2, 1),
            })

    return sorted(similar, key=lambda x: x["similarity"], reverse=True)[:3]


def _generate_recommendations(district: str, risk_score: float,
                               risk_level: str, contributions: list) -> list:
    """Rule-based рекомендации для оператора."""
    recs = []
    top_factors = [c["feature"] for c in contributions[:3]]

    if "unemployment_rate" in top_factors or "youth_unemployment_rate" in top_factors:
        recs.append({
            "priority": "HIGH",
            "action":   "Активировать программу занятости «Еңбек»",
            "expected": "Снижение безработицы на 2-3% за 3 месяца",
        })
    if "social_appeals_total" in top_factors or "social_poverty" in top_factors:
        recs.append({
            "priority": "HIGH",
            "action":   "Направить выездную бригаду соцзащиты",
            "expected": "Охват 500+ домохозяйств за месяц",
        })
    if "police_domestic_violence" in top_factors:
        recs.append({
            "priority": "CRITICAL",
            "action":   "Усилить патрулирование, открыть кризисный центр",
            "expected": "Снижение обращений по ДН на 20%",
        })
    if "overdue_credit_rate" in top_factors:
        recs.append({
            "priority": "MEDIUM",
            "action":   "Запустить программу реструктуризации долгов",
            "expected": "Снижение просрочки на 15% за квартал",
        })

    if not recs:
        recs.append({
            "priority": "LOW",
            "action":   "Плановый мониторинг, встречи с населением",
            "expected": "Поддержание текущего уровня",
        })

    return recs

