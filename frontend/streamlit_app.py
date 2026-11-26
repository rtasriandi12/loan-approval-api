"""
streamlit_app.py - Front-end untuk Loan Approval Predictor API.

Front-end ini TIDAK memuat model sendiri. Semua prediksi dikirim ke FastAPI
(POST /predict), sehingga setiap prediksi tetap tercatat di database API.

Jalankan API lebih dulu (uvicorn app:app --reload), lalu di terminal lain:
    streamlit run frontend/streamlit_app.py
"""

import os

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 60

EDUCATION_LABELS = {
    "Graduate": "Lulusan perguruan tinggi",
    "Not Graduate": "Bukan lulusan perguruan tinggi",
}
AREA_LABELS = {
    "Urban": "Perkotaan (Urban)",
    "Semiurban": "Pinggiran kota (Semiurban)",
    "Rural": "Pedesaan (Rural)",
}
TERM_OPTIONS = [12, 36, 60, 84, 120, 180, 240, 300, 360, 480]
LLM_SOURCE_LABELS = {
    "ok": "Gemini",
    "fallback": "penjelasan otomatis (Gemini tidak tersedia)",
    "skipped": "tidak diminta",
}
# Warna grafik: biru = Disetujui, oranye = Ditolak (pasangan aman untuk buta warna)
SERIES_COLORS = ["#257de0", "#f47230"]


def fmt_number(value: float, decimals: int = 0) -> str:
    """Format angka gaya Indonesia: 12345.6 -> '12.346'."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_percent(ratio: float, decimals: int = 1) -> str:
    """0.851 -> '85,1%'."""
    return fmt_number(ratio * 100, decimals) + "%"


def call_api(method: str, base_url: str, path: str, **kwargs):
    """Panggil API. Mengembalikan (True, data) jika sukses, (False, pesan) jika gagal."""
    try:
        response = requests.request(method, f"{base_url}{path}", timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.exceptions.ConnectionError:
        return False, (
            f"Tidak bisa terhubung ke API di {base_url}. "
            "Pastikan server sudah jalan: uvicorn app:app --reload"
        )
    except requests.exceptions.Timeout:
        return False, "API terlalu lama merespons. Coba lagi."
    except requests.exceptions.RequestException as exc:
        return False, f"Gagal memanggil API: {exc}"

    try:
        data = response.json()
    except ValueError:
        data = {"detail": response.text}

    if response.ok:
        return True, data

    if not isinstance(data, dict):
        return False, f"HTTP {response.status_code}: {data}"
    message = f"HTTP {response.status_code}: {data.get('detail', 'terjadi kesalahan')}"
    for err in data.get("errors") or []:
        message += f"\n- {err.get('field')}: {err.get('message')}"
    return False, message


st.set_page_config(page_title="Prediksi Persetujuan Pinjaman", page_icon="🏦", layout="wide")

# ----------------------------------------------------------------------------
# Sidebar: koneksi ke API
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Koneksi API")
    api_url = st.text_input("Alamat API", value=DEFAULT_API_URL).strip().rstrip("/")
    ok, health = call_api("GET", api_url, "/health")
    if ok:
        if health.get("model_loaded"):
            st.success("API aktif, model siap")
        else:
            st.warning("API aktif, tetapi model belum dimuat. Jalankan python train.py.")
        st.caption(f"Versi model: {health.get('model_version') or '-'}")
        if health.get("llm_configured"):
            st.caption(f"Gemini: aktif ({health.get('llm_model')})")
        else:
            st.caption("Gemini: belum diatur, penjelasan memakai mode fallback")
    else:
        st.error(health)
    st.markdown(f"[Buka Swagger UI]({api_url}/docs)")

st.title("🏦 Prediksi Persetujuan Pinjaman")
st.caption(
    "Isi data pengajuan, lalu model machine learning memprediksi apakah pinjaman disetujui. "
    "Setiap prediksi dicatat di database API."
)

tab_predict, tab_history, tab_stats, tab_model = st.tabs(
    ["📝 Prediksi", "🗂️ Riwayat", "📊 Statistik", "🧠 Tentang Model"]
)

# ----------------------------------------------------------------------------
# Tab 1: Prediksi
# ----------------------------------------------------------------------------
with tab_predict:
    with st.form("form_pengajuan"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Profil pemohon**")
            married = st.radio("Status pernikahan", ["Menikah", "Belum menikah"], horizontal=True)
            dependents = st.number_input(
                "Jumlah tanggungan", min_value=0, max_value=20, value=0, step=1
            )
            education = st.selectbox(
                "Pendidikan", list(EDUCATION_LABELS), format_func=lambda key: EDUCATION_LABELS[key]
            )
            self_employed = st.radio("Pekerjaan", ["Karyawan", "Wiraswasta"], horizontal=True)
            property_area = st.selectbox(
                "Lokasi properti",
                list(AREA_LABELS),
                index=1,
                format_func=lambda key: AREA_LABELS[key],
            )
        with right:
            st.markdown("**Keuangan & pinjaman**")
            applicant_income = st.number_input(
                "Pendapatan bulanan pemohon", min_value=0.0, value=5000.0, step=100.0
            )
            coapplicant_income = st.number_input(
                "Pendapatan bulanan pendamping (0 jika tidak ada)",
                min_value=0.0,
                value=0.0,
                step=100.0,
            )
            loan_amount = st.number_input(
                "Jumlah pinjaman (dalam ribuan)", min_value=1.0, value=130.0, step=5.0
            )
            loan_amount_term = st.selectbox(
                "Tenor (bulan)", TERM_OPTIONS, index=TERM_OPTIONS.index(360)
            )
            credit_history = st.radio(
                "Riwayat kredit", ["Memenuhi pedoman", "Tidak memenuhi pedoman"], horizontal=True
            )
        st.caption("Angka pendapatan dan pinjaman mengikuti skala dataset Kaggle (bukan Rupiah).")
        explain = st.checkbox("Sertakan penjelasan dari Gemini (LLM)", value=True)
        submitted = st.form_submit_button("Prediksi sekarang", type="primary")

    if submitted:
        payload = {
            "married": married == "Menikah",
            "dependents": int(dependents),
            "education": education,
            "self_employed": self_employed == "Wiraswasta",
            "applicant_income": float(applicant_income),
            "coapplicant_income": float(coapplicant_income),
            "loan_amount": float(loan_amount),
            "loan_amount_term": int(loan_amount_term),
            "credit_history": 1 if credit_history == "Memenuhi pedoman" else 0,
            "property_area": property_area,
        }
        with st.spinner("Mengirim data ke API..."):
            ok, data = call_api(
                "POST", api_url, "/predict", json=payload, params={"explain": str(explain).lower()}
            )
        if ok:
            st.session_state["last_result"] = data
        else:
            st.session_state.pop("last_result", None)
            st.error(data)

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        probability = float(result["probability_approved"])
        indicators = result["indicators"]
        if result["approved"]:
            st.success(f"✅ **Diprediksi DISETUJUI** (tercatat sebagai log #{result['id']})")
        else:
            st.error(f"❌ **Diprediksi DITOLAK** (tercatat sebagai log #{result['id']})")

        col1, col2, col3 = st.columns(3)
        col1.metric("Peluang disetujui", fmt_percent(probability))
        col2.metric(
            "Perkiraan cicilan pokok / bulan",
            fmt_number(indicators["estimated_monthly_installment"]),
        )
        col3.metric("Cicilan / pendapatan", fmt_percent(indicators["installment_to_income_ratio"]))
        st.progress(min(max(probability, 0.0), 1.0))

        if result.get("explanation"):
            st.markdown("**Penjelasan untuk pemohon**")
            st.info(result["explanation"])
        source = LLM_SOURCE_LABELS.get(result.get("llm_status"), "-")
        note = f" ({result['llm_note']})" if result.get("llm_note") else ""
        st.caption(
            f"Sumber penjelasan: {source}{note} · model {result['model_version']} · "
            f"{result['latency_ms']:.0f} ms"
        )
        with st.expander("Lihat respons JSON dari API"):
            st.json(result)

# ----------------------------------------------------------------------------
# Tab 2: Riwayat
# ----------------------------------------------------------------------------
with tab_history:
    st.subheader("Riwayat prediksi")
    col_limit, col_filter, col_reload = st.columns(3)
    limit = col_limit.number_input("Jumlah baris", min_value=5, max_value=200, value=20, step=5)
    status_filter = col_filter.selectbox("Filter hasil", ["Semua", "Disetujui", "Ditolak"])
    col_reload.write("")
    col_reload.button("🔄 Muat ulang")  # tombol apa pun memicu Streamlit menjalankan ulang halaman

    params = {"limit": int(limit)}
    if status_filter != "Semua":
        params["prediction"] = status_filter
    ok, rows = call_api("GET", api_url, "/history", params=params)
    if not ok:
        st.error(rows)
    elif not rows:
        st.info("Belum ada prediksi. Coba buat prediksi di tab Prediksi.")
    else:
        history_df = pd.DataFrame(rows)
        columns = [
            "id",
            "created_at",
            "prediction",
            "probability_approved",
            "credit_history",
            "applicant_income",
            "coapplicant_income",
            "loan_amount",
            "loan_amount_term",
            "property_area",
            "llm_status",
            "latency_ms",
        ]
        st.dataframe(
            history_df[columns],
            hide_index=True,
            column_config={
                "probability_approved": st.column_config.ProgressColumn(
                    "peluang disetujui", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
        st.caption("Sumber: endpoint GET /history (tabel prediction_logs di SQLite).")

# ----------------------------------------------------------------------------
# Tab 3: Statistik
# ----------------------------------------------------------------------------
with tab_stats:
    st.subheader("Statistik prediksi")
    ok, stats = call_api("GET", api_url, "/stats")
    if not ok:
        st.error(stats)
    elif stats["total_predictions"] == 0:
        st.info("Belum ada prediksi yang tercatat.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total prediksi", stats["total_predictions"])
        col2.metric("Disetujui", stats["approved"])
        col3.metric("Ditolak", stats["rejected"])
        col4.metric("Persentase disetujui", fmt_percent(stats["approval_rate"]))

        area_df = pd.DataFrame(
            [
                {
                    "Lokasi properti": AREA_LABELS.get(area, area),
                    "Disetujui": item["approved"],
                    "Ditolak": item["total"] - item["approved"],
                }
                for area, item in stats["by_property_area"].items()
            ]
        ).set_index("Lokasi properti")
        st.markdown("**Hasil prediksi per lokasi properti**")
        st.bar_chart(area_df, color=SERIES_COLORS)
        st.dataframe(area_df)
        st.caption(
            f"Rata-rata peluang disetujui: {fmt_percent(stats['avg_probability_approved'])} · "
            f"Penjelasan dari Gemini: {stats['llm_ok']} dari {stats['total_predictions']} prediksi · "
            f"Rata-rata waktu proses: {fmt_number(stats['avg_latency_ms'])} ms"
        )

# ----------------------------------------------------------------------------
# Tab 4: Tentang model
# ----------------------------------------------------------------------------
with tab_model:
    ok, info = call_api("GET", api_url, "/model-info")
    if not ok:
        st.error(info)
    else:
        st.subheader(info["model_name"])
        st.caption(
            f"Versi {info['model_version']} · dilatih {info.get('trained_at') or '-'} · "
            f"ambang keputusan {info.get('threshold', 0.5)}"
        )
        test_metrics = info.get("test_metrics") or {}
        if test_metrics:
            col1, col2, col3 = st.columns(3)
            col1.metric("Akurasi (data uji)", fmt_percent(test_metrics["accuracy"]))
            col2.metric("F1-macro (data uji)", fmt_number(test_metrics["f1_macro"], 3))
            col3.metric("ROC-AUC (data uji)", fmt_number(test_metrics["roc_auc"], 3))

            matrix = test_metrics["confusion_matrix"]
            st.markdown("**Confusion matrix (data uji)**")
            st.dataframe(
                pd.DataFrame(
                    matrix["matrix"],
                    index=[f"Aktual {label}" for label in matrix["labels"]],
                    columns=[f"Prediksi {label}" for label in matrix["labels"]],
                )
            )

        comparison = [
            {
                "Model": f"{info['model_name']} (terpilih)",
                "Akurasi": test_metrics.get("accuracy"),
                "F1-macro": test_metrics.get("f1_macro"),
            }
        ] + [
            {"Model": name, "Akurasi": item["accuracy"], "F1-macro": item["f1_macro"]}
            for name, item in (info.get("baselines") or {}).items()
        ]
        st.markdown("**Perbandingan dengan baseline (data uji)**")
        st.dataframe(pd.DataFrame(comparison), hide_index=True)

        if info.get("top_features"):
            st.markdown("**Fitur paling berpengaruh**")
            st.dataframe(pd.DataFrame(info["top_features"]), hide_index=True)
