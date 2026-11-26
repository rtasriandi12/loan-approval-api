"""
service.py - Logika inti aplikasi: load model, prediksi, lalu catat ke database.

Dipisah dari app.py supaya app.py fokus pada urusan HTTP (endpoint, validasi,
kode status), sedangkan logika di sini bisa diuji tanpa menjalankan server.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

import database
import llm
from features import RAW_COLUMNS

logger = logging.getLogger("loan_api.service")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "loan_model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
DEFAULT_THRESHOLD = 0.5

MODEL_MISSING_MESSAGE = (
    "Model belum dimuat. Jalankan 'python train.py' untuk membuat model/loan_model.pkl, "
    "lalu restart server."
)


class ModelNotLoadedError(RuntimeError):
    """Dilempar jika /predict dipanggil sebelum model berhasil di-load."""


class ModelStore:
    """Menyimpan pipeline model dan metadata-nya selama server berjalan."""

    def __init__(self) -> None:
        self.pipeline = None
        self.info: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @property
    def version(self) -> Optional[str]:
        return self.info.get("model_version") if self.is_loaded else None

    @property
    def threshold(self) -> float:
        return float(self.info.get("threshold", DEFAULT_THRESHOLD))

    @property
    def top_feature_labels(self) -> list[str]:
        labels: list[str] = []
        for item in self.info.get("top_features", []):
            label = item.get("label") or item.get("feature")
            if label and label not in labels:
                labels.append(label)
        return labels[:3]

    def load(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
        pipeline = joblib.load(model_path)
        info = {}
        if metrics_path.exists():
            info = json.loads(metrics_path.read_text(encoding="utf-8"))
        info.setdefault("model_name", type(pipeline[-1]).__name__)
        info.setdefault("model_version", "unknown")
        self.pipeline, self.info = pipeline, info


model_store = ModelStore()


def to_model_frame(application: dict) -> pd.DataFrame:
    """Ubah input API ke format kolom dataset asli yang dikenal pipeline model."""
    row = {
        "Married": "Yes" if application["married"] else "No",
        "Dependents": "3+" if application["dependents"] >= 3 else str(application["dependents"]),
        "Education": application["education"],
        "Self_Employed": "Yes" if application["self_employed"] else "No",
        "ApplicantIncome": float(application["applicant_income"]),
        "CoapplicantIncome": float(application["coapplicant_income"]),
        "LoanAmount": float(application["loan_amount"]),
        "Loan_Amount_Term": float(application["loan_amount_term"]),
        "Credit_History": float(application["credit_history"]),
        "Property_Area": application["property_area"],
    }
    return pd.DataFrame([row], columns=RAW_COLUMNS)


def compute_indicators(application: dict) -> dict:
    total_income = application["applicant_income"] + application["coapplicant_income"]
    installment = application["loan_amount"] * 1000 / application["loan_amount_term"]
    return {
        "total_income": round(total_income, 2),
        "estimated_monthly_installment": round(installment, 2),
        "installment_to_income_ratio": round(installment / total_income, 4),
    }


def predict_and_log(application: dict, explain: bool = True) -> dict:
    """Prediksi satu pengajuan, minta penjelasan (opsional), lalu simpan ke database."""
    if not model_store.is_loaded:
        raise ModelNotLoadedError(MODEL_MISSING_MESSAGE)

    started = time.perf_counter()
    pipeline = model_store.pipeline
    approved_index = list(pipeline.classes_).index(1)  # kelas 1 = Disetujui (Y)
    probability = float(pipeline.predict_proba(to_model_frame(application))[0][approved_index])
    approved = probability >= model_store.threshold

    result = {
        "prediction": "Disetujui" if approved else "Ditolak",
        "approved": approved,
        "probability_approved": round(probability, 4),
        "threshold": model_store.threshold,
        "indicators": compute_indicators(application),
    }

    if explain:
        llm_result = llm.explain(application, result, model_store.top_feature_labels)
    else:
        llm_result = {"text": None, "status": "skipped", "model": None, "note": None}

    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    record = {
        "created_at": created_at,
        "married": int(application["married"]),
        "dependents": application["dependents"],
        "education": application["education"],
        "self_employed": int(application["self_employed"]),
        "applicant_income": application["applicant_income"],
        "coapplicant_income": application["coapplicant_income"],
        "loan_amount": application["loan_amount"],
        "loan_amount_term": application["loan_amount_term"],
        "credit_history": application["credit_history"],
        "property_area": application["property_area"],
        "prediction": result["prediction"],
        "probability_approved": result["probability_approved"],
        "model_version": model_store.version,
        "llm_status": llm_result["status"],
        "llm_model": llm_result["model"],
        "explanation": llm_result["text"],
        "latency_ms": latency_ms,
    }
    log_id = database.insert_log(record)

    logger.info(
        "Prediksi #%s: %s (p=%.3f) | llm=%s | %.0f ms | input=%s",
        log_id,
        result["prediction"],
        probability,
        llm_result["status"],
        latency_ms,
        json.dumps(application, ensure_ascii=False),
    )

    return {
        "id": log_id,
        "created_at": created_at,
        **result,
        "explanation": llm_result["text"],
        "llm_status": llm_result["status"],
        "llm_note": llm_result["note"],
        "model_version": model_store.version,
        "latency_ms": latency_ms,
    }
