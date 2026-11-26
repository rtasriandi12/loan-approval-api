# Loan Approval Predictor API

API prediksi persetujuan pinjaman berbasis machine learning. Dibangun dengan **FastAPI**,
setiap prediksi dicatat ke **SQLite**, dan hasilnya dijelaskan dalam bahasa awam oleh **Gemini (LLM)**.

> Tugas Besar *Python Programming for AI* (rubythalib.ai) · Topik: Prediksi Persetujuan Pinjaman (klasifikasi)

## Deskripsi singkat

Aplikasi menerima data pengajuan pinjaman dalam format JSON melalui `POST /predict`, lalu
model klasifikasi (scikit-learn) memprediksi apakah pengajuan **Disetujui** atau **Ditolak**
beserta peluangnya. Setiap prediksi tersimpan di tabel `prediction_logs` sehingga riwayatnya
bisa di-query. Jika API key Gemini diisi, hasil prediksi juga dijelaskan dalam bahasa awam.
Front-end Streamlit (opsional) memanggil API yang sama, jadi prediksi dari mana pun tetap tercatat.

## Fitur

- **`POST /predict`**: validasi input dengan Pydantic, prediksi + peluang, indikator cicilan, penjelasan LLM
- **Logging**: setiap prediksi masuk ke SQLite; setiap request tercatat di terminal dan `logs/app.log`
- **Query riwayat**: `GET /history`, `GET /history/{log_id}`, `GET /stats`
- **Transparansi model**: `GET /model-info` (metrik evaluasi) dan `GET /health` (status layanan)
- **Penanganan error**: 422 input tidak valid, 404 log tidak ada, 503 model belum dimuat,
  500 gagal menyimpan log; panggilan Gemini dibungkus `try/except` dengan penjelasan cadangan
- **Front-end Streamlit**: form prediksi, tabel riwayat, statistik, dan info model

## Alur kerja

```
Pengguna (Swagger UI /docs atau Streamlit)
          |  JSON
          v
FastAPI  POST /predict
          |-- validasi input ............ schemas.py (Pydantic)
          |-- prediksi .................. model/loan_model.pkl (pipeline scikit-learn)
          |-- penjelasan bahasa awam .... llm.py (Gemini; jika gagal -> penjelasan cadangan)
          |-- simpan log ................ database.py -> SQLite (tabel prediction_logs)
          v
Response JSON: id log, prediksi, peluang, indikator, penjelasan
```

Model yang **memutuskan**; Gemini hanya **menjelaskan** dan tidak bisa mengubah hasil prediksi.

## Dataset

[Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
(Kaggle), file `train_u6lujuX_CVtuZ9i.csv`: 614 baris, 13 kolom, target `Loan_Status` (Y/N).
Data mengandung nilai kosong di beberapa kolom penting (`Credit_History`, `LoanAmount`,
`Self_Employed`, dan lain-lain). Cara mengunduh: lihat [`data/README.md`](data/README.md).

## Model

| Tahap | Isi |
|---|---|
| Rekayasa fitur (`features.py`) | log total pendapatan, log jumlah pinjaman, rasio cicilan terhadap pendapatan, jumlah tanggungan numerik |
| Preprocessing | imputasi nilai kosong (median / modus), one-hot encoding, standardisasi |
| Kandidat model | Logistic Regression, Logistic Regression (balanced), Random Forest, Gradient Boosting |
| Pemilihan | 5-fold stratified cross-validation pada 80% data, metrik **F1-macro** |
| Evaluasi | 20% data uji (tidak dipakai saat training) + 2 baseline pembanding |

**Mengapa F1-macro?** Kelas tidak seimbang (sekitar 69% disetujui). Model yang selalu menjawab
"Disetujui" sudah mendapat akurasi sekitar 69% walau tidak berguna, jadi akurasi saja menyesatkan.
F1-macro menilai kemampuan model pada kedua kelas secara seimbang.

**Baseline pembanding:** (1) selalu "Disetujui" dan (2) aturan sederhana "disetujui jika
`Credit_History = 1`".

### Hasil training

Perbandingan model (5-fold cross-validation pada 491 data latih):

| Model | Akurasi | F1-macro | ROC-AUC |
|---|---|---|---|
| **Logistic Regression (terpilih)** | 0,798 | **0,709** | 0,734 |
| Logistic Regression (balanced) | 0,729 | 0,669 | 0,733 |
| Random Forest | 0,798 | 0,707 | 0,736 |
| Gradient Boosting | 0,788 | 0,705 | 0,731 |

Evaluasi pada 123 data uji:

| Model | Akurasi | F1-macro | ROC-AUC |
|---|---|---|---|
| Baseline: selalu "Disetujui" | 0,691 | 0,409 | 0,500 |
| Baseline: aturan `Credit_History = 1` | 0,854 | 0,802 | 0,770 |
| **Logistic Regression** | **0,854** | **0,802** | **0,872** |

Confusion matrix data uji: dari 38 pengajuan yang aktualnya ditolak, 21 tertebak benar;
dari 85 yang aktualnya disetujui, 84 tertebak benar.

**Interpretasi.** Riwayat kredit adalah faktor yang paling dominan (koefisien 3,15, jauh di atas
fitur lain), sesuai ekspektasi di dunia perbankan. Pada ambang 0,5, keputusan model sama dengan
aturan riwayat kredit. Namun ROC-AUC model jauh lebih tinggi (0,872 dibanding 0,770): peluang
yang dihasilkan model mengurutkan risiko pemohon lebih baik, karena ikut mempertimbangkan lokasi
properti, status pernikahan, dan rasio cicilan terhadap pendapatan. Model juga jauh lebih baik
daripada tebakan "selalu disetujui" (F1-macro 0,409 menjadi 0,802). Kelemahannya, recall kelas
Ditolak masih 0,55: sebagian pengajuan berisiko tetap diprediksi disetujui.

Seluruh hasil (perbandingan model, classification report, confusion matrix, baseline, dan fitur
paling berpengaruh) dicetak oleh `python train.py`, disimpan di `model/metrics.json`, dan bisa
dilihat lewat `GET /model-info` atau tab **Tentang Model** di Streamlit.

## Struktur folder

```
loan-approval-api/
├── app.py                 # FastAPI: endpoint, penanganan error, logging request
├── service.py             # logika inti: load model, prediksi, simpan log
├── schemas.py             # skema request/response (Pydantic) + contoh untuk Swagger
├── database.py            # SQLite: buat tabel, simpan & query log
├── llm.py                 # penjelasan dari Gemini + penjelasan cadangan
├── features.py            # rekayasa fitur (dipakai train.py dan API)
├── train.py               # training, evaluasi, simpan model
├── model/                 # loan_model.pkl & metrics.json (hasil train.py)
├── data/                  # tempat dataset Kaggle
├── frontend/
│   └── streamlit_app.py   # front-end Streamlit (opsional)
├── scripts/
│   ├── send_samples.py    # kirim contoh request ke API
│   └── show_db.py         # tampilkan skema & isi tabel database
├── requirements.txt
├── .env.example           # contoh konfigurasi API key Gemini
└── README.md
```

## Instalasi

Disarankan Python 3.10 sampai 3.12 (sesuai panduan kursus).

```bash
git clone https://github.com/rtasriandi12/loan-approval-api.git
cd loan-approval-api
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Konfigurasi Gemini (opsional).** Salin `.env.example` menjadi `.env`
(`copy .env.example .env` di Windows, `cp .env.example .env` di macOS/Linux), lalu isi
`GEMINI_API_KEY`. Tanpa key, API tetap berjalan normal dengan penjelasan cadangan.

## Menjalankan

1. **Latih model** (opsional; model hasil training sudah tersedia di `model/loan_model.pkl`.
   Untuk melatih ulang, unduh dulu dataset ke folder `data/`, lihat [`data/README.md`](data/README.md)):
   ```bash
   python train.py
   ```
2. **Jalankan API**, lalu buka Swagger UI di <http://127.0.0.1:8000/docs>:
   ```bash
   uvicorn app:app --reload
   ```
3. **Front-end** (opsional, di terminal kedua dengan venv aktif):
   ```bash
   streamlit run frontend/streamlit_app.py
   ```
4. **Contoh data & bukti database** (opsional):
   ```bash
   python scripts/send_samples.py
   python scripts/show_db.py
   ```

## Endpoint

| Method | Path | Fungsi |
|---|---|---|
| `POST` | `/predict?explain=true` | Prediksi satu pengajuan dan simpan log |
| `GET` | `/history?limit=20&offset=0&prediction=Ditolak` | Riwayat prediksi, terbaru lebih dulu |
| `GET` | `/history/{log_id}` | Detail satu log |
| `GET` | `/stats` | Ringkasan statistik prediksi |
| `GET` | `/model-info` | Info dan metrik evaluasi model |
| `GET` | `/health` | Status model, database, dan Gemini |

Di Swagger UI, endpoint `POST /predict` menyediakan tiga contoh input siap pakai: profil kuat,
profil berisiko, dan input tidak valid (untuk menguji validasi).

### Contoh request

```json
{
  "married": true,
  "dependents": 1,
  "education": "Graduate",
  "self_employed": false,
  "applicant_income": 5800,
  "coapplicant_income": 1500,
  "loan_amount": 130,
  "loan_amount_term": 360,
  "credit_history": 1,
  "property_area": "Semiurban"
}
```

### Contoh response (angka ilustrasi)

```json
{
  "id": 12,
  "created_at": "2026-11-26T16:20:05+07:00",
  "prediction": "Disetujui",
  "approved": true,
  "probability_approved": 0.8514,
  "threshold": 0.5,
  "indicators": {
    "total_income": 7300.0,
    "estimated_monthly_installment": 361.11,
    "installment_to_income_ratio": 0.0495
  },
  "explanation": "Pengajuan Anda diprediksi disetujui ...",
  "llm_status": "ok",
  "llm_note": null,
  "model_version": "logistic-regression-20261126-1612",
  "latency_ms": 1234.5
}
```

`llm_status` bernilai `ok` (penjelasan dari Gemini), `fallback` (Gemini tidak tersedia, alasannya
ada di `llm_note`), atau `skipped` (dipanggil dengan `explain=false`).

### Aturan validasi input

| Field | Aturan |
|---|---|
| `married`, `self_employed` | boolean |
| `dependents` | bilangan bulat 0-20 (nilai >= 3 diperlakukan sebagai "3+") |
| `education` | `Graduate` atau `Not Graduate` |
| `applicant_income`, `coapplicant_income` | >= 0; total keduanya harus > 0 |
| `loan_amount` | > 0, dalam ribuan (130 = 130.000) |
| `loan_amount_term` | 12-480 bulan |
| `credit_history` | `1` (memenuhi pedoman) atau `0` |
| `property_area` | `Urban`, `Semiurban`, atau `Rural` |
| field lain | ditolak (mis. mengirim `gender` menghasilkan 422) |

Contoh respons 422:

```json
{
  "detail": "Input tidak valid. Periksa kembali data yang dikirim.",
  "errors": [
    {"field": "dependents", "message": "Input should be greater than or equal to 0"},
    {"field": "loan_amount", "message": "Input should be greater than 0"}
  ]
}
```

## Skema database

Tabel `prediction_logs` di `predictions.db` (dibuat otomatis saat API start):

| Kolom | Isi |
|---|---|
| `id`, `created_at` | nomor log dan waktu prediksi |
| `married` ... `property_area` | seluruh input pemohon (10 kolom) |
| `prediction`, `probability_approved` | hasil model |
| `model_version` | versi model yang dipakai (berguna saat model dilatih ulang) |
| `llm_status`, `llm_model`, `explanation` | status dan isi penjelasan LLM |
| `latency_ms` | waktu proses request |

Contoh query:

```sql
SELECT prediction, COUNT(*) AS jumlah, ROUND(AVG(probability_approved), 3) AS rata2_peluang
FROM prediction_logs
GROUP BY prediction;
```

## Catatan desain

- **Kolom `Gender` sengaja tidak dipakai.** Keputusan kredit tidak semestinya bergantung pada
  jenis kelamin; model hanya memakai kondisi keuangan, riwayat kredit, dan data pengajuan.
- **Model memutuskan, LLM menjelaskan.** Prediksi tidak pernah bergantung pada Gemini, sehingga
  `/predict` tetap berfungsi walau API key kosong, kuota habis, atau jaringan bermasalah.
- **Front-end tidak memuat model sendiri.** Semua prediksi lewat API agar log tetap lengkap.
- **Skala angka mengikuti dataset** (bukan Rupiah); `loan_amount` dalam ribuan.
- **Ambang keputusan 0,5** pada peluang disetujui (tersimpan di `metrics.json`).

## Troubleshooting

| Masalah | Solusi |
|---|---|
| Model gagal di-load / `InconsistentVersionWarning` | Versi scikit-learn berbeda dengan saat training. Pasang ulang dari `requirements.txt`, lalu jalankan `python train.py`. |
| `Can't get attribute 'add_features'` | Jalankan `uvicorn` dari dalam folder project agar `features.py` bisa di-import. |
| PowerShell: *running scripts is disabled* | Jalankan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, atau pakai Command Prompt. |
| Port 8000 sudah dipakai | `uvicorn app:app --reload --port 8001`, lalu ubah alamat API di sidebar Streamlit. |
| Penjelasan selalu `fallback` | Cek isi `.env` dan pesan di `llm_note`. Jika model tidak tersedia, ganti `GEMINI_MODEL`. |

## Source code

Repository: <https://github.com/rtasriandi12/loan-approval-api>

File `.env` (API key), database, log, dan dataset CSV sengaja tidak ikut di-commit
(lihat `.gitignore`). Model hasil training (`model/loan_model.pkl` dan `model/metrics.json`)
ikut di-commit agar API bisa langsung dijalankan tanpa training ulang.
