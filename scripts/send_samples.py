"""
send_samples.py - Kirim beberapa contoh pengajuan ke API untuk mengisi riwayat prediksi.

Berguna untuk membuat bahan dokumentasi (log request/response & isi database).
Pastikan API sudah berjalan (uvicorn app:app --reload), lalu dari folder project:

    python scripts/send_samples.py              # dengan penjelasan Gemini
    python scripts/send_samples.py --no-explain # tanpa Gemini (lebih cepat)
"""

import argparse
import json

import requests

SAMPLES = [
    {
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
    {
        "married": False,
        "dependents": 0,
        "education": "Graduate",
        "self_employed": False,
        "applicant_income": 3200,
        "coapplicant_income": 0,
        "loan_amount": 95,
        "loan_amount_term": 360,
        "credit_history": 1,
        "property_area": "Urban",
    },
    {
        "married": True,
        "dependents": 2,
        "education": "Not Graduate",
        "self_employed": False,
        "applicant_income": 2500,
        "coapplicant_income": 1800,
        "loan_amount": 120,
        "loan_amount_term": 360,
        "credit_history": 1,
        "property_area": "Rural",
    },
    {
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
    {
        "married": True,
        "dependents": 0,
        "education": "Graduate",
        "self_employed": True,
        "applicant_income": 9500,
        "coapplicant_income": 0,
        "loan_amount": 300,
        "loan_amount_term": 360,
        "credit_history": 0,
        "property_area": "Urban",
    },
    {
        "married": True,
        "dependents": 1,
        "education": "Graduate",
        "self_employed": False,
        "applicant_income": 4100,
        "coapplicant_income": 2200,
        "loan_amount": 160,
        "loan_amount_term": 240,
        "credit_history": 1,
        "property_area": "Semiurban",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Kirim contoh pengajuan ke POST /predict")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Alamat API")
    parser.add_argument("--no-explain", action="store_true", help="Jangan minta penjelasan Gemini")
    args = parser.parse_args()

    params = {"explain": "false" if args.no_explain else "true"}
    for i, payload in enumerate(SAMPLES, start=1):
        print(f"\n=== Request {i}: POST {args.url}/predict?explain={params['explain']}")
        print(json.dumps(payload, ensure_ascii=False))
        try:
            response = requests.post(f"{args.url}/predict", json=payload, params=params, timeout=60)
        except requests.exceptions.ConnectionError:
            print("Tidak bisa terhubung ke API. Jalankan dulu: uvicorn app:app --reload")
            return
        print(f"--- Response {response.status_code}")
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
