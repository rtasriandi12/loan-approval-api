"""
llm.py - Penjelasan hasil prediksi dalam bahasa awam memakai Gemini API (Sesi 13).

Pembagian peran:
  - Model machine learning (scikit-learn) yang MEMUTUSKAN prediksi.
  - Gemini hanya MENJELASKAN hasil itu ke bahasa awam; tidak mengubah keputusan.

Pemanggilan Gemini dibungkus try/except. Jika API key belum diisi, paket belum
terpasang, kuota habis, atau jaringan bermasalah, API tetap mengembalikan
prediksi dengan penjelasan otomatis berbasis aturan (status "fallback").
"""

import logging
import os
from typing import Optional

try:
    from google import genai
    from google.genai import types
except ImportError:  # paket google-genai belum terpasang
    genai = None
    types = None

logger = logging.getLogger("loan_api.llm")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_KEY = "ISI_API_KEY_GEMINI_ANDA"
TIMEOUT_MS = 20_000  # batas tunggu respons Gemini (milidetik)

SYSTEM_INSTRUCTION = (
    "Kamu adalah asisten analis kredit yang menjelaskan hasil prediksi model machine "
    "learning kepada calon peminjam awam. Gunakan bahasa Indonesia yang sopan, jelas, "
    "dan ringkas. Jangan mengubah atau meragukan keputusan model, jangan mengarang "
    "angka baru, dan jangan memakai format markdown."
)


def _api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def current_model() -> str:
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def is_configured() -> bool:
    key = _api_key()
    return genai is not None and bool(key) and key != PLACEHOLDER_KEY


def _fmt(value: float) -> str:
    """Format angka gaya Indonesia: 130000 -> '130.000'."""
    return f"{value:,.0f}".replace(",", ".")


def _pct(ratio: float) -> str:
    """Format persen gaya Indonesia: 0.0503 -> '5,0%'."""
    return f"{ratio * 100:.1f}".replace(".", ",") + "%"


def build_prompt(application: dict, result: dict, top_features: list[str]) -> str:
    ind = result["indicators"]
    keputusan = "DISETUJUI" if result["approved"] else "DITOLAK"
    lines = [
        "Data pengajuan pinjaman:",
        f"- Status menikah: {'ya' if application['married'] else 'tidak'}",
        f"- Jumlah tanggungan: {application['dependents']}",
        "- Pendidikan: "
        + (
            "lulusan perguruan tinggi"
            if application["education"] == "Graduate"
            else "bukan lulusan perguruan tinggi"
        ),
        f"- Wiraswasta: {'ya' if application['self_employed'] else 'tidak'}",
        f"- Total pendapatan per bulan: {_fmt(ind['total_income'])}",
        f"- Jumlah pinjaman: {_fmt(application['loan_amount'] * 1000)} "
        f"dengan tenor {application['loan_amount_term']} bulan",
        "- Riwayat kredit: "
        + ("memenuhi pedoman" if application["credit_history"] == 1 else "tidak memenuhi pedoman"),
        f"- Lokasi properti: {application['property_area']}",
        "",
        "Hasil model machine learning:",
        f"- Prediksi: {keputusan}",
        f"- Peluang disetujui menurut model: {result['probability_approved'] * 100:.0f}%",
        f"- Perkiraan cicilan pokok per bulan (tanpa bunga): "
        f"{_fmt(ind['estimated_monthly_installment'])} "
        f"atau {_pct(ind['installment_to_income_ratio'])} dari total pendapatan",
    ]
    if top_features:
        lines.append(
            "- Faktor yang secara umum paling berpengaruh pada model: " + ", ".join(top_features)
        )
    lines += [
        "",
        "Tugas: jelaskan hasil ini kepada pemohon dalam maksimal 4 kalimat. Sebutkan 1-2 faktor "
        "yang kemungkinan paling memengaruhi hasil, beri 1 saran praktis, dan tutup dengan "
        "pengingat singkat bahwa ini hasil prediksi model, bukan keputusan resmi lembaga keuangan.",
    ]
    return "\n".join(lines)


def fallback_explanation(application: dict, result: dict) -> str:
    """Penjelasan berbasis aturan sederhana, dipakai saat Gemini tidak tersedia."""
    ind = result["indicators"]
    keputusan = "DISETUJUI" if result["approved"] else "DITOLAK"
    parts = [
        f"Model memprediksi pengajuan ini {keputusan} dengan peluang disetujui "
        f"{result['probability_approved'] * 100:.0f}%."
    ]
    if application["credit_history"] == 1:
        parts.append(
            "Riwayat kredit pemohon memenuhi pedoman, faktor yang paling membedakan "
            "pengajuan disetujui dan ditolak di data latih."
        )
    else:
        parts.append(
            "Riwayat kredit pemohon tidak memenuhi pedoman; di data latih kondisi ini "
            "paling sering berujung penolakan."
        )
    parts.append(
        f"Perkiraan cicilan pokok sekitar {_fmt(ind['estimated_monthly_installment'])} per bulan "
        f"atau {_pct(ind['installment_to_income_ratio'])} dari total pendapatan."
    )
    parts.append("Ini hasil prediksi model, bukan keputusan resmi lembaga keuangan.")
    return " ".join(parts)


def _build_client(api_key: str):
    options = {"timeout": TIMEOUT_MS}
    # Matikan percobaan ulang otomatis (jika didukung versi SDK) agar /predict tidak
    # menunggu terlalu lama saat Gemini bermasalah; kita langsung pakai fallback.
    retry_options_cls = getattr(types, "HttpRetryOptions", None)
    if retry_options_cls is not None:
        options["retry_options"] = retry_options_cls(attempts=1)
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(**options))


def explain(application: dict, result: dict, top_features: Optional[list[str]] = None) -> dict:
    """Minta penjelasan ke Gemini. Selalu mengembalikan dict:
    {"text": str, "status": "ok" | "fallback", "model": str, "note": str | None}
    """
    model_name = current_model()

    if genai is None:
        note = "Paket google-genai belum terpasang (pip install -r requirements.txt)."
    elif not is_configured():
        note = "GEMINI_API_KEY belum diisi di file .env."
    else:
        try:
            client = _build_client(_api_key())
            response = client.models.generate_content(
                model=model_name,
                contents=build_prompt(application, result, top_features or []),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.4,
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Gemini mengembalikan respons kosong.")
            return {"text": text, "status": "ok", "model": model_name, "note": None}
        except Exception as exc:  # noqa: BLE001 - apa pun errornya, prediksi tetap jalan
            logger.warning("Gemini gagal dipanggil (%s): %s", type(exc).__name__, exc)
            note = f"Gemini gagal dipanggil: {type(exc).__name__}: {str(exc)[:200]}"

    return {
        "text": fallback_explanation(application, result),
        "status": "fallback",
        "model": model_name,
        "note": note,
    }
