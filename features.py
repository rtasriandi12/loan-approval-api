"""
features.py - Rekayasa fitur (feature engineering) untuk model persetujuan pinjaman.

Modul ini dipakai di dua tempat:
  1. train.py   -> saat melatih model
  2. service.py -> saat FastAPI me-load ulang model untuk prediksi

Fungsi add_features() ikut tersimpan di dalam pipeline model (.pkl) sebagai
referensi "features.add_features". Karena itu fungsi ini SENGAJA ditaruh di
modul terpisah: kalau ditulis langsung di train.py, file model akan gagal
di-load dari aplikasi lain (error "Can't get attribute 'add_features'").
"""

import numpy as np
import pandas as pd

# Kolom mentah dataset yang dipakai sebagai input model.
# Kolom Gender sengaja TIDAK dipakai (lihat README, bagian "Catatan desain").
RAW_COLUMNS = [
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]
TARGET_COLUMN = "Loan_Status"

# Kolom yang masuk ke tahap preprocessing setelah add_features()
NUMERIC_FEATURES = [
    "TotalIncome_log",
    "LoanAmount_log",
    "Loan_Amount_Term",
    "Installment_to_Income",
    "Dependents_num",
]
BINARY_FEATURES = ["Credit_History"]
CATEGORICAL_FEATURES = ["Married", "Education", "Self_Employed", "Property_Area"]

# Nama fitur dalam bahasa awam (dipakai untuk penjelasan & laporan)
FEATURE_LABELS = {
    "Credit_History": "riwayat kredit",
    "TotalIncome_log": "total pendapatan",
    "LoanAmount_log": "jumlah pinjaman",
    "Loan_Amount_Term": "tenor pinjaman",
    "Installment_to_Income": "rasio cicilan terhadap pendapatan",
    "Dependents_num": "jumlah tanggungan",
    "Married": "status pernikahan",
    "Education": "pendidikan",
    "Self_Employed": "status wiraswasta",
    "Property_Area": "lokasi properti",
}


def feature_label(name: str) -> str:
    """Ubah nama fitur model (mis. 'Property_Area_Rural') ke bahasa awam."""
    for key, label in FEATURE_LABELS.items():
        if name == key or name.startswith(key + "_"):
            return label
    return name


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan fitur turunan dari kolom mentah dataset.

    - TotalIncome_log       : log(1 + pendapatan pemohon + pendamping)
    - LoanAmount_log        : log(1 + jumlah pinjaman)
    - Installment_to_Income : cicilan pokok per bulan / total pendapatan
    - Dependents_num        : jumlah tanggungan sebagai angka ("3+" -> 3)

    Nilai kosong (NaN) dibiarkan apa adanya; nanti diisi oleh SimpleImputer
    di dalam pipeline, sehingga statistik pengisinya hanya dipelajari dari
    data latih (mencegah kebocoran data).
    """
    df = df.copy()
    applicant = pd.to_numeric(df["ApplicantIncome"], errors="coerce")
    coapplicant = pd.to_numeric(df["CoapplicantIncome"], errors="coerce").fillna(0)
    loan_amount = pd.to_numeric(df["LoanAmount"], errors="coerce")
    term = pd.to_numeric(df["Loan_Amount_Term"], errors="coerce")

    total_income = applicant + coapplicant
    # LoanAmount di dataset dalam satuan ribuan; cicilan dihitung tanpa bunga
    installment = loan_amount * 1000 / term

    df["TotalIncome_log"] = np.log1p(total_income)
    df["LoanAmount_log"] = np.log1p(loan_amount)
    df["Installment_to_Income"] = installment / total_income.where(total_income > 0)
    df["Dependents_num"] = pd.to_numeric(
        df["Dependents"].replace({"3+": "3"}), errors="coerce"
    ).astype(float)
    return df
