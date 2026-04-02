"""
ml_model.py — SocialRadar Final
Загружает Танжарықтың bundle (socialradar_v2_bundle формат)
SR_TRAIN_ON_STARTUP=false по умолчанию
"""
import os, logging
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

TRAIN_ON_STARTUP = os.getenv("SR_TRAIN_ON_STARTUP", "false").lower() == "true"
MODEL_PATH = Path(os.getenv("SR_MODEL_PATH", "models/model.pkl"))

FEATURE_LABELS = {
    "unemployment_rate":         "Уровень безработицы (%)",
    "unemployment_rate_lag1":    "Безработица (лаг 1 мес)",
    "unemployment_rate_lag2":    "Безработица (лаг 2 мес)",
    "unemployment_rate_roll3":   "Безработица (скол. 3 мес)",
    "social_appeals_total":      "Обращения в соцслужбы",
    "social_appeals_total_lag1": "Обращения (лаг 1 мес)",
    "social_appeals_total_roll3":"Обращения (скол. 3 мес)",
    "police_calls_total":        "Вызовы полиции",
    "police_calls_total_lag1":   "Полиция (лаг 1 мес)",
    "police_calls_total_roll3":  "Полиция (скол. 3 мес)",
    "below_subsistence_pct":     "Ниже прожиточного минимума (%)",
    "overdue_credit_rate":       "Просрочка кредитов (%)",
    "sin_month":                 "Сезонность (sin)",
    "cos_month":                 "Сезонность (cos)",
    "income_per_capita_kzt":     "Доход на душу (тг)",
    "real_money_income_index":   "Индекс реальных доходов",
    "hh_cash_food_expenditure_kzt": "Расходы на еду (тг)",
}

def _risk_level(s: float) -> str:
    if s >= 75: return "Критический"
    if s >= 55: return "Высокий"
    if s >= 35: return "Средний"
    return "Низкий"

class SocialRadarML:
    def __init__(self, bundle: dict):
        self.scaler        = bundle["scaler"]
        self.anomaly_model = bundle["anomaly_model"]
        self.risk_model    = bundle["risk_model"]
        self._feature_cols = bundle["feature_cols"]
        self._format       = bundle.get("format_version", "unknown")
        self.forecast_models: dict = {}
        self._shap_available = False
        logger.info(f"Bundle loaded: {self._format}, features={len(self._feature_cols)}")

    def train_forecast(self, df: pd.DataFrame):
        """Обучает линейные модели прогноза по районам."""
        from sklearn.linear_model import LinearRegression
        for district in df["district"].unique():
            d = df[df["district"] == district].sort_values("month")
            if len(d) >= 3:
                reg = LinearRegression().fit(
                    np.arange(len(d)).reshape(-1, 1), d["risk_score"].values
                )
                self.forecast_models[district] = {
                    "model": reg,
                    "last_idx": len(d) - 1,
                    "last_month": d["month"].iloc[-1],
                }

    def predict_risk(self, features: dict) -> dict:
        X = pd.DataFrame([{f: features.get(f, 0) for f in self._feature_cols}])
        X_scaled = self.scaler.transform(X)

        risk = float(np.clip(self.risk_model.predict(X_scaled)[0], 0, 100))
        is_anomaly = self.anomaly_model.predict(X_scaled)[0] == -1
        anomaly_score = float(self.anomaly_model.decision_function(X_scaled)[0])

        # Feature importance explainability (LinearRegression — coef * scaled_value)
        coefs = np.abs(self.risk_model.coef_) if hasattr(self.risk_model, "coef_") else np.ones(len(self._feature_cols))
        X_arr = X_scaled[0]
        contributions = []
        for i, feat in enumerate(self._feature_cols):
            coef = float(coefs[i]) if i < len(coefs) else 0
            val_scaled = float(X_arr[i])
            contrib = float(self.risk_model.coef_[i] * val_scaled) if hasattr(self.risk_model, "coef_") else 0
            contributions.append({
                "feature":     feat,
                "label":       FEATURE_LABELS.get(feat, feat),
                "value":       features.get(feat, 0),
                "contribution": round(contrib, 2),
                "direction":   "up" if contrib > 0 else "down",
                "importance":  round(coef, 4),
                "shap_value":  None,
            })
        contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)

        return {
            "risk_score":         round(risk, 1),
            "is_anomaly":         bool(is_anomaly),
            "anomaly_score":      round(anomaly_score, 3),
            "risk_level":         _risk_level(risk),
            "contributions":      contributions[:8],
            "explanation_method": "linear_coef",
        }

    def forecast(self, district: str, months_ahead: int = 4) -> list:
        if district not in self.forecast_models:
            return []
        fm = self.forecast_models[district]
        last_month = fm["last_month"]
        y, m = int(last_month.split("-")[0]), int(last_month.split("-")[1])
        future = []
        for i in range(1, months_ahead + 1):
            m += 1
            if m > 12: m = 1; y += 1
            future.append(f"{y}-{m:02d}")
        return [
            {"month": month, "predicted_risk": round(float(np.clip(fm["model"].predict([[fm["last_idx"]+i+1]])[0], 0, 100)), 1), "risk_level": _risk_level(float(fm["model"].predict([[fm["last_idx"]+i+1]])[0]))}
            for i, month in enumerate(future)
        ]

    def generate_briefing(self, district: str, risk_score: float, contributions: list, forecast: list) -> str:
        level = _risk_level(risk_score)
        top = [c["label"] for c in contributions[:3]]
        trend = ""
        if forecast:
            last = forecast[-1]["predicted_risk"]
            if last > risk_score + 5: trend = "📈 Тренд ухудшается."
            elif last < risk_score - 5: trend = "📉 Тренд улучшается."
            else: trend = "➡️ Ситуация стабильна."
        urgency = {"Критический":"⚠️ НЕМЕДЛЕННОЕ ВМЕШАТЕЛЬСТВО","Высокий":"🔶 ПРИОРИТЕТНОЕ ВНИМАНИЕ","Средний":"🔷 ПЛАНОВЫЙ МОНИТОРИНГ","Низкий":"✅ ПОД КОНТРОЛЕМ"}.get(level,"")
        rec = {"Критический":"Выездная бригада соцзащиты + усиленное патрулирование.","Высокий":"Встречи с населением + программы занятости.","Средний":"Плановый мониторинг.","Низкий":"Поддержание текущего уровня."}.get(level,"")
        factors_str = "\n".join([f"• {t}" for t in top])
        return f"{urgency}\n\nРайон: {district}\nИндекс риска: {risk_score}/100 ({level})\n\nКлючевые факторы:\n{factors_str}\n\n{trend}\n\nРекомендация: {rec}\n\n⚠️ AI рекомендует — финальное решение за оператором."


_instance: SocialRadarML | None = None

def get_model() -> SocialRadarML:
    global _instance
    if _instance is not None:
        return _instance

    if MODEL_PATH.exists():
        logger.info(f"Loading model bundle from {MODEL_PATH}")
        bundle = joblib.load(str(MODEL_PATH))
        _instance = SocialRadarML(bundle)
        # Train forecast models
        try:
            from dataset import get_dataset
            df = get_dataset()
            _instance.train_forecast(df)
            logger.info("Forecast models trained")
        except Exception as e:
            logger.warning(f"Forecast training skipped: {e}")
        return _instance

    if TRAIN_ON_STARTUP:
        logger.warning("SR_TRAIN_ON_STARTUP=true — training now")
        from dataset import get_dataset
        from sklearn.ensemble import IsolationForest, RandomForestRegressor
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.linear_model import LinearRegression

        df = get_dataset()
        feat_cols = [c for c in df.columns if c not in ["district","month","risk_score","month_num","district_code","year"]]
        X = df[feat_cols].fillna(0)
        y = df["risk_score"].values
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        risk_model = LinearRegression().fit(X_scaled, y)
        anomaly_model = IsolationForest(contamination=0.1, random_state=42).fit(X_scaled)
        bundle = {"scaler":scaler,"risk_model":risk_model,"anomaly_model":anomaly_model,"feature_cols":list(feat_cols),"format_version":"demo_generated"}
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, str(MODEL_PATH))
        _instance = SocialRadarML(bundle)
        _instance.train_forecast(df)
        return _instance

    raise RuntimeError(
        f"Model not found at {MODEL_PATH}. "
        "Run: python ml/train_model.py OR set SR_TRAIN_ON_STARTUP=true"
    )
