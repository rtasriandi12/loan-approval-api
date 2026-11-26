"""
database.py - Penyimpanan log prediksi di SQLite.

Setiap prediksi yang lewat POST /predict dicatat lengkap di tabel
prediction_logs: input pemohon, hasil prediksi, peluang, versi model,
status penjelasan LLM, dan waktu proses.

Contoh query manual (mis. dengan DB Browser for SQLite):
    SELECT id, created_at, prediction, probability_approved
    FROM prediction_logs ORDER BY id DESC LIMIT 10;
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT    NOT NULL,
    -- input pemohon
    married               INTEGER NOT NULL CHECK (married IN (0, 1)),
    dependents            INTEGER NOT NULL,
    education             TEXT    NOT NULL,
    self_employed         INTEGER NOT NULL CHECK (self_employed IN (0, 1)),
    applicant_income      REAL    NOT NULL,
    coapplicant_income    REAL    NOT NULL,
    loan_amount           REAL    NOT NULL,
    loan_amount_term      INTEGER NOT NULL,
    credit_history        INTEGER NOT NULL CHECK (credit_history IN (0, 1)),
    property_area         TEXT    NOT NULL,
    -- hasil model
    prediction            TEXT    NOT NULL CHECK (prediction IN ('Disetujui', 'Ditolak')),
    probability_approved  REAL    NOT NULL,
    model_version         TEXT    NOT NULL,
    -- penjelasan LLM
    llm_status            TEXT    NOT NULL,
    llm_model             TEXT,
    explanation           TEXT,
    -- performa
    latency_ms            REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_created_at ON prediction_logs (created_at);
CREATE INDEX IF NOT EXISTS idx_logs_prediction ON prediction_logs (prediction);
"""

INSERT_COLUMNS = [
    "created_at",
    "married",
    "dependents",
    "education",
    "self_employed",
    "applicant_income",
    "coapplicant_income",
    "loan_amount",
    "loan_amount_term",
    "credit_history",
    "property_area",
    "prediction",
    "probability_approved",
    "model_version",
    "llm_status",
    "llm_model",
    "explanation",
    "latency_ms",
]


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Buka koneksi, commit jika sukses, rollback jika gagal, lalu tutup."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)


def ping() -> bool:
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1")
        return True
    except sqlite3.Error:
        return False


def insert_log(record: dict) -> int:
    """Simpan satu log prediksi dan kembalikan id-nya."""
    columns = ", ".join(INSERT_COLUMNS)
    placeholders = ", ".join("?" for _ in INSERT_COLUMNS)
    values = [record[column] for column in INSERT_COLUMNS]
    with get_connection() as conn:
        cursor = conn.execute(
            f"INSERT INTO prediction_logs ({columns}) VALUES ({placeholders})", values
        )
        return int(cursor.lastrowid)


def fetch_logs(limit: int = 20, offset: int = 0, prediction: Optional[str] = None) -> list[dict]:
    query = "SELECT * FROM prediction_logs"
    params: list = []
    if prediction:
        query += " WHERE prediction = ?"
        params.append(prediction)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params += [limit, offset]
    with get_connection() as conn:
        return [dict(row) for row in conn.execute(query, params).fetchall()]


def fetch_log(log_id: int) -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM prediction_logs WHERE id = ?", (log_id,)).fetchone()
    return dict(row) if row else None


def fetch_stats() -> dict:
    with get_connection() as conn:
        overall = conn.execute(
            """
            SELECT COUNT(*)                                     AS total,
                   COALESCE(SUM(prediction = 'Disetujui'), 0)   AS approved,
                   COALESCE(SUM(prediction = 'Ditolak'), 0)     AS rejected,
                   AVG(probability_approved)                    AS avg_probability,
                   COALESCE(SUM(llm_status = 'ok'), 0)          AS llm_ok,
                   AVG(latency_ms)                              AS avg_latency_ms,
                   MIN(created_at)                              AS first_at,
                   MAX(created_at)                              AS last_at
            FROM prediction_logs
            """
        ).fetchone()
        areas = conn.execute(
            """
            SELECT property_area,
                   COUNT(*)                        AS total,
                   SUM(prediction = 'Disetujui')   AS approved
            FROM prediction_logs
            GROUP BY property_area
            ORDER BY property_area
            """
        ).fetchall()

    total = overall["total"]
    return {
        "total_predictions": total,
        "approved": overall["approved"],
        "rejected": overall["rejected"],
        "approval_rate": round(overall["approved"] / total, 4) if total else None,
        "avg_probability_approved": (
            round(overall["avg_probability"], 4) if overall["avg_probability"] is not None else None
        ),
        "llm_ok": overall["llm_ok"],
        "avg_latency_ms": (
            round(overall["avg_latency_ms"], 1) if overall["avg_latency_ms"] is not None else None
        ),
        "first_prediction_at": overall["first_at"],
        "last_prediction_at": overall["last_at"],
        "by_property_area": {
            row["property_area"]: {
                "total": row["total"],
                "approved": row["approved"],
                "approval_rate": round(row["approved"] / row["total"], 4),
            }
            for row in areas
        },
    }
