"""
app.py - Loan Approval Predictor API (FastAPI).

Jalankan dari folder project:
    uvicorn app:app --reload

Lalu buka Swagger UI di http://127.0.0.1:8000/docs
"""

import logging
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

import database
import llm
import service
from schemas import (
    PREDICT_EXAMPLES,
    ErrorResponse,
    HealthResponse,
    LoanApplication,
    ModelInfoResponse,
    PredictionLog,
    PredictionResponse,
    StatsResponse,
    ValidationErrorResponse,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")  # GEMINI_API_KEY & GEMINI_MODEL dibaca dari file .env

# ----------------------------------------------------------------------------
# Logging: tampil di terminal dan tersimpan di logs/app.log
# ----------------------------------------------------------------------------
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("loan_api")

APP_TITLE = "Loan Approval Predictor API"
APP_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Dijalankan sekali saat server start: siapkan database & load model."""
    database.init_db()
    logger.info("Database siap: %s", database.DB_PATH.name)
    try:
        service.model_store.load()
        logger.info(
            "Model dimuat: %s (versi %s)",
            service.model_store.info.get("model_name"),
            service.model_store.version,
        )
    except FileNotFoundError:
        logger.error("File model belum ada. Jalankan 'python train.py' lalu restart server.")
    except Exception:  # noqa: BLE001 - mis. versi scikit-learn berbeda dengan saat training
        logger.exception(
            "Model gagal di-load. Pastikan versi library sesuai requirements.txt, "
            "lalu jalankan ulang 'python train.py'."
        )
    if llm.is_configured():
        logger.info("Gemini aktif (model %s)", llm.current_model())
    else:
        logger.warning("GEMINI_API_KEY belum diisi; penjelasan memakai mode fallback.")
    yield


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=(
        "API prediksi persetujuan pinjaman berbasis machine learning (scikit-learn). "
        "Setiap prediksi dicatat ke database SQLite, dan hasilnya dapat dijelaskan "
        "dalam bahasa awam oleh Gemini (LLM)."
    ),
    lifespan=lifespan,
)


# ----------------------------------------------------------------------------
# Middleware & penanganan error
# ----------------------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "%s %s -> %s (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    errors = []
    for err in exc.errors():
        loc = [str(part) for part in err.get("loc", ())]
        if loc and loc[0] in ("body", "query", "path"):
            loc = loc[1:]
        errors.append({"field": ".".join(loc) or "(body)", "message": err.get("msg", "")})
    logger.warning("Input tidak valid pada %s: %s", request.url.path, errors)
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Input tidak valid. Periksa kembali data yang dikirim.",
            "errors": errors,
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("Error tak terduga pada %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Terjadi kesalahan internal pada server. Lihat logs/app.log."},
    )


# ----------------------------------------------------------------------------
# Endpoint
# ----------------------------------------------------------------------------
@app.get("/", tags=["Info"], summary="Info singkat API")
def root():
    return {
        "app": APP_TITLE,
        "version": APP_VERSION,
        "docs": "/docs",
        "endpoints": [
            "POST /predict",
            "GET /history",
            "GET /history/{log_id}",
            "GET /stats",
            "GET /model-info",
            "GET /health",
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"], summary="Cek status layanan")
def health():
    db_ok = database.ping()
    model_loaded = service.model_store.is_loaded
    return {
        "status": "ok" if db_ok and model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_version": service.model_store.version,
        "database": "ok" if db_ok else "error",
        "llm_configured": llm.is_configured(),
        "llm_model": llm.current_model(),
    }


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["Info"],
    summary="Informasi & metrik evaluasi model",
    responses={503: {"model": ErrorResponse, "description": "Model belum dimuat"}},
)
def model_info():
    if not service.model_store.is_loaded:
        raise HTTPException(status_code=503, detail=service.MODEL_MISSING_MESSAGE)
    return service.model_store.info


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediksi"],
    summary="Prediksi persetujuan pinjaman",
    description=(
        "Menerima data pengajuan (JSON), mengembalikan prediksi Disetujui/Ditolak beserta "
        "peluangnya, lalu mencatat hasilnya ke database. Pilih contoh input pada tombol "
        "**Examples** di bawah."
    ),
    responses={
        422: {"model": ValidationErrorResponse, "description": "Input tidak valid"},
        500: {"model": ErrorResponse, "description": "Gagal menyimpan log ke database"},
        503: {"model": ErrorResponse, "description": "Model belum dimuat"},
    },
)
def predict(
    application: Annotated[LoanApplication, Body(openapi_examples=PREDICT_EXAMPLES)],
    explain: Annotated[
        bool,
        Query(
            description="Minta penjelasan bahasa awam dari Gemini. Isi false agar respons lebih cepat."
        ),
    ] = True,
):
    try:
        return service.predict_and_log(application.model_dump(), explain=explain)
    except service.ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        logger.exception("Gagal menyimpan log prediksi ke database")
        raise HTTPException(
            status_code=500,
            detail="Prediksi gagal dicatat ke database, sehingga hasil tidak dikembalikan. Coba lagi.",
        ) from exc


@app.get(
    "/history",
    response_model=list[PredictionLog],
    tags=["Riwayat"],
    summary="Riwayat prediksi (terbaru lebih dulu)",
)
def history(
    limit: Annotated[int, Query(ge=1, le=200, description="Jumlah data yang diambil")] = 20,
    offset: Annotated[int, Query(ge=0, description="Lewati sejumlah data (paging)")] = 0,
    prediction: Annotated[
        Optional[Literal["Disetujui", "Ditolak"]],
        Query(description="Filter berdasarkan hasil prediksi"),
    ] = None,
):
    return database.fetch_logs(limit=limit, offset=offset, prediction=prediction)


@app.get(
    "/history/{log_id}",
    response_model=PredictionLog,
    tags=["Riwayat"],
    summary="Detail satu log prediksi",
    responses={404: {"model": ErrorResponse, "description": "Log tidak ditemukan"}},
)
def history_detail(log_id: Annotated[int, PathParam(ge=1, description="ID log prediksi")]):
    row = database.fetch_log(log_id)
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"Log prediksi dengan id {log_id} tidak ditemukan."
        )
    return row


@app.get(
    "/stats", response_model=StatsResponse, tags=["Riwayat"], summary="Ringkasan statistik prediksi"
)
def stats():
    return database.fetch_stats()
