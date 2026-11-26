"""
show_db.py - Tampilkan skema dan isi tabel prediction_logs (bukti logging lewat query SQL).

Jalankan dari folder project:
    python scripts/show_db.py            # 10 log terakhir
    python scripts/show_db.py --limit 25
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "predictions.db"

QUERY_LOGS = """
SELECT id, created_at, prediction, probability_approved, credit_history,
       applicant_income, coapplicant_income, loan_amount, loan_amount_term,
       property_area, model_version, llm_status, latency_ms
FROM prediction_logs
ORDER BY id DESC
LIMIT ?
"""

QUERY_SUMMARY = """
SELECT prediction, COUNT(*) AS jumlah, ROUND(AVG(probability_approved), 3) AS rata2_peluang
FROM prediction_logs
GROUP BY prediction
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Lihat isi database prediksi")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    if not DB_PATH.exists():
        print(f"Database belum ada ({DB_PATH.name}). Jalankan API dan lakukan prediksi dulu.")
        return

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    with sqlite3.connect(DB_PATH) as conn:
        schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'prediction_logs'"
        ).fetchone()
        print("=== Skema tabel ===")
        print(schema[0] if schema else "(tabel belum dibuat)")

        print(f"\n=== Query: {args.limit} log prediksi terakhir ===")
        print(QUERY_LOGS.strip())
        logs = pd.read_sql_query(QUERY_LOGS, conn, params=(args.limit,))
        print()
        print(logs.to_string(index=False) if not logs.empty else "(belum ada data)")

        print("\n=== Query: ringkasan per hasil prediksi ===")
        print(QUERY_SUMMARY.strip())
        print()
        print(pd.read_sql_query(QUERY_SUMMARY, conn).to_string(index=False))


if __name__ == "__main__":
    main()
