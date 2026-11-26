"""
schemas.py - Skema request/response API (Pydantic).

Validasi input dilakukan di sini, sehingga data yang sampai ke model
dijamin lengkap, bertipe benar, dan berada pada rentang yang masuk akal.
Input yang tidak valid otomatis ditolak FastAPI dengan status 422.
"""

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

PredictionLabel = Literal["Disetujui", "Ditolak"]
LLMStatus = Literal["ok", "fallback", "skipped"]


# ----------------------------------------------------------------------------
# Request
# ----------------------------------------------------------------------------
class LoanApplication(BaseModel):
    """Data satu pengajuan pinjaman."""

    model_config = ConfigDict(extra="forbid")  # field tak dikenal -> ditolak (422)

    married: bool = Field(..., description="Apakah pemohon sudah menikah?")
    dependents: int = Field(
        ...,
        ge=0,
        le=20,
        description="Jumlah tanggungan. Nilai >= 3 diperlakukan sama dengan '3+' di dataset.",
    )
    education: Literal["Graduate", "Not Graduate"] = Field(
        ..., description="Graduate = lulusan perguruan tinggi, Not Graduate = bukan."
    )
    self_employed: bool = Field(..., description="Apakah pemohon wiraswasta?")
    applicant_income: float = Field(
        ..., ge=0, le=1_000_000, description="Pendapatan bulanan pemohon (skala dataset)."
    )
    coapplicant_income: float = Field(
        0,
        ge=0,
        le=1_000_000,
        description="Pendapatan bulanan pemohon pendamping; isi 0 jika tidak ada.",
    )
    loan_amount: float = Field(
        ..., gt=0, le=10_000, description="Jumlah pinjaman dalam RIBUAN (mis. 130 = 130.000)."
    )
    loan_amount_term: int = Field(
        360, ge=12, le=480, description="Tenor pinjaman dalam bulan (12-480)."
    )
    credit_history: Literal[0, 1] = Field(
        ..., description="1 = riwayat kredit memenuhi pedoman, 0 = tidak memenuhi."
    )
    property_area: Literal["Urban", "Semiurban", "Rural"] = Field(
        ..., description="Lokasi properti: Urban (kota), Semiurban (pinggiran), Rural (desa)."
    )

    @model_validator(mode="after")
    def check_total_income(self) -> "LoanApplication":
        if self.applicant_income + self.coapplicant_income <= 0:
            raise ValueError("Total pendapatan (pemohon + pendamping) harus lebih dari 0.")
        return self


# Contoh yang muncul sebagai pilihan di Swagger UI (/docs)
PREDICT_EXAMPLES = {
    "profil_kuat": {
        "summary": "Profil kuat (riwayat kredit baik)",
        "value": {
            "married": True,
            "dependents": 1,
            "education": "Graduate",
            "self_employed": False,
            "applicant_income": 5800,
            "coapplicant_income": 1500,
            "loan_amount": 130,
            "loan_amount_term": 360,
            "credit_history": 1,
            "property_area": "Semiurban",
        },
    },
    "profil_berisiko": {
        "summary": "Profil berisiko (riwayat kredit buruk)",
        "value": {
            "married": False,
            "dependents": 3,
            "education": "Not Graduate",
            "self_employed": True,
            "applicant_income": 2300,
            "coapplicant_income": 0,
            "loan_amount": 180,
            "loan_amount_term": 180,
            "credit_history": 0,
            "property_area": "Rural",
        },
    },
    "input_tidak_valid": {
        "summary": "Input tidak valid (untuk menguji validasi)",
        "value": {
            "married": True,
            "dependents": -1,
            "education": "SMA",
            "self_employed": False,
            "applicant_income": 5000,
            "loan_amount": 0,
            "loan_amount_term": 360,
            "credit_history": 2,
            "property_area": "Urban",
        },
    },
}


# ----------------------------------------------------------------------------
# Response
# ----------------------------------------------------------------------------
class APIModel(BaseModel):
    # izinkan nama field berawalan "model_" (mis. model_version) tanpa peringatan Pydantic
    model_config = ConfigDict(protected_namespaces=())


class Indicators(APIModel):
    total_income: float = Field(..., description="Pendapatan pemohon + pendamping per bulan.")
    estimated_monthly_installment: float = Field(
        ..., description="Perkiraan cicilan pokok per bulan (tanpa bunga)."
    )
    installment_to_income_ratio: float = Field(
        ..., description="Cicilan pokok dibagi total pendapatan (0.10 = 10%)."
    )


class PredictionResponse(APIModel):
    id: int = Field(..., description="ID log prediksi di database.")
    created_at: str
    prediction: PredictionLabel
    approved: bool
    probability_approved: float = Field(..., ge=0, le=1)
    threshold: float
    indicators: Indicators
    explanation: Optional[str] = Field(None, description="Penjelasan bahasa awam.")
    llm_status: LLMStatus = Field(
        ...,
        description="ok = dari Gemini, fallback = penjelasan otomatis, skipped = tidak diminta.",
    )
    llm_note: Optional[str] = Field(None, description="Alasan jika Gemini tidak dipakai.")
    model_version: str
    latency_ms: float


class PredictionLog(APIModel):
    id: int
    created_at: str
    married: bool
    dependents: int
    education: str
    self_employed: bool
    applicant_income: float
    coapplicant_income: float
    loan_amount: float
    loan_amount_term: int
    credit_history: int
    property_area: str
    prediction: PredictionLabel
    probability_approved: float
    model_version: str
    llm_status: str
    llm_model: Optional[str] = None
    explanation: Optional[str] = None
    latency_ms: float


class AreaStats(APIModel):
    total: int
    approved: int
    approval_rate: float


class StatsResponse(APIModel):
    total_predictions: int
    approved: int
    rejected: int
    approval_rate: Optional[float] = None
    avg_probability_approved: Optional[float] = None
    llm_ok: int = Field(..., description="Jumlah prediksi yang penjelasannya berhasil dari Gemini.")
    avg_latency_ms: Optional[float] = None
    first_prediction_at: Optional[str] = None
    last_prediction_at: Optional[str] = None
    by_property_area: dict[str, AreaStats]


class HealthResponse(APIModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str] = None
    database: Literal["ok", "error"]
    llm_configured: bool
    llm_model: str


class ModelInfoResponse(APIModel):
    model_name: str
    model_version: str
    trained_at: Optional[str] = None
    threshold: float = 0.5
    selection_metric: Optional[str] = None
    features_used: list[str] = []
    test_metrics: dict[str, Any] = {}
    baselines: dict[str, Any] = {}
    cv_results: dict[str, Any] = {}
    top_features: list[dict[str, Any]] = []
    dataset: dict[str, Any] = {}


class ErrorResponse(APIModel):
    detail: str


class FieldError(APIModel):
    field: str
    message: str


class ValidationErrorResponse(APIModel):
    detail: str
    errors: list[FieldError]
