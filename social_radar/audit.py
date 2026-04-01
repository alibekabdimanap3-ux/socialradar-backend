"""
audit.py — Human-in-the-loop audit trail
Railway-compatible: in-memory storage (resets on restart)
"""
import os
import json
from datetime import datetime

# In-memory storage (Railway has ephemeral filesystem)
_AUDIT_RECORDS = []

# Try to use file if writable (local dev)
AUDIT_FILE = "audit_trail.json"

def load_audit() -> list:
    global _AUDIT_RECORDS
    if not _AUDIT_RECORDS and os.path.exists(AUDIT_FILE):
        try:
            with open(AUDIT_FILE, "r", encoding="utf-8") as f:
                _AUDIT_RECORDS = json.load(f)
        except Exception:
            pass
    return _AUDIT_RECORDS

def save_audit(records: list):
    global _AUDIT_RECORDS
    _AUDIT_RECORDS = records
    try:
        with open(AUDIT_FILE, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    except Exception:
        pass  # Railway ephemeral fs — skip file write

def add_decision(district: str, action: str, operator: str, comment: str = "", risk_score: float = 0):
    records = load_audit()
    record = {
        "id": len(records) + 1,
        "timestamp": datetime.now().isoformat(),
        "district": district,
        "action": action,
        "operator": operator,
        "comment": comment,
        "risk_score": risk_score,
    }
    records.append(record)
    save_audit(records)
    return record
