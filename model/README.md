# Folder model

Isi folder ini dibuat otomatis oleh `python train.py`:

| File | Isi |
|---|---|
| `loan_model.pkl` | Pipeline lengkap (rekayasa fitur, imputasi, encoding/scaling, model). Di-load oleh FastAPI saat server start. |
| `metrics.json` | Hasil evaluasi: perbandingan model (cross-validation), metrik data uji, baseline, fitur paling berpengaruh, dan versi library saat training. |

Commit kedua file ini ke GitHub agar penilai bisa langsung menjalankan API tanpa training ulang.
Model hanya dijamin bisa di-load dengan versi scikit-learn yang sama seperti saat training
(lihat `requirements.txt` dan bagian `environment` di `metrics.json`).
