"""
audit.py v3 — Human-in-the-loop audit trail
SQLite (локал) или in-memory (Railway ephemeral)
"""
import os, json, logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "")
AUDIT_FILE = Path(os.getenv("SR_AUDIT_FILE", "audit_trail.json"))

# In-memory fallback (Railway ephemeral)
_memory_store: list = []

def _use_file() -> bool:
    return not DATABASE_URL and not os.getenv("RAILWAY_ENVIRONMENT")

def load_audit() -> list:
    if _use_file() and AUDIT_FILE.exists():
        try:
            return json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return list(_memory_store)

def save_audit(records: list):
    if _use_file():
        AUDIT_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

def add_decision(district:str, action:str, operator:str, comment:str="", risk_score:float=0) -> dict:
    # Sanitize — no PII
    operator = str(operator)[:50]
    comment  = str(comment)[:200]

    records = load_audit()
    record = {
        "id":        len(records)+1,
        "timestamp": datetime.now().isoformat(),
        "district":  district,
        "action":    action,
        "operator":  operator,
        "comment":   comment,
        "risk_score":risk_score,
    }
    records.append(record)
    _memory_store.append(record)
    save_audit(records)
    logger.info(f"Decision logged: {action} on {district} by {operator}")
    return record
