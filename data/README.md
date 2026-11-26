# Folder data

Dataset: **Loan Prediction Problem Dataset** (Kaggle)
https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

## Cara menyiapkan

1. Buka link di atas, klik **Download** (perlu login Kaggle), lalu ekstrak file zip-nya.
2. Salin file `train_u6lujuX_CVtuZ9i.csv` ke folder ini. Boleh diganti nama menjadi
   `loan_train.csv`, tetapi tidak wajib: `train.py` otomatis mencari file CSV di folder
   ini yang memiliki kolom `Loan_Status`.
3. Jalankan `python train.py` dari folder project.

File `test_Y3wMUE5_7gLdaTN.csv` tidak dipakai karena tidak memiliki label `Loan_Status`.

## Ringkasan data

- 614 baris, 13 kolom; target `Loan_Status` (Y = disetujui, N = ditolak), sekitar 69% Y
- Data kotor: ada nilai kosong di `Gender`, `Married`, `Dependents`, `Self_Employed`,
  `LoanAmount`, `Loan_Amount_Term`, dan `Credit_History`
- `LoanAmount` dalam satuan ribuan, `Loan_Amount_Term` dalam bulan

Lisensi dataset di Kaggle tercatat "Unknown", jadi file CSV tidak ikut di-commit ke
GitHub (lihat `.gitignore`). Siapa pun bisa mengunduhnya langsung dari link di atas.
