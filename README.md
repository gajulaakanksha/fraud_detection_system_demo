# Fraud Detection API

A FastAPI-based fraud detection service that trains an XGBoost classifier on a synthetic transaction dataset and exposes prediction endpoints.

## Project Structure

```
fraud_detection/
├── app.py
├── train_model.py
├── requirements.txt
├── fraud_dataset.csv
├── README.md
├── .gitignore
└── model/
    ├── fraud_model.pkl
    ├── label_encoder.pkl
    └── features.pkl
```

## Install

```powershell
pip install -r requirements.txt
```

## Train locally

```powershell
python train_model.py
```

## Run API locally

```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

## Run API with model from S3

Create a `.env` file in the project root with these values:

```env
AWS_DEFAULT_REGION=Insert Region Here
S3_MODEL_BUCKET=Insert Bucket Name Here
S3_MODEL_PREFIX=Insert Model Prefix Here
```

Then start the server:

```powershell
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

The application will fetch the latest object under that prefix and save it to `model/fraud_model.pkl` before loading.

## Endpoints

### Health

`GET /health`

### Model info

`GET /model/info`

### Single prediction

`POST /predict`

Body example:

```json
{
  "transaction_id": "TXN100011",
  "Transaction_Type": "Withdraw",
  "Location": "International",
  "Device_Type": "Mobile",
  "Time_of_Day": "Late Night",
  "Amount_USD": 189.00,
  "User_ID": "USR100002",
  "IP_Address": "45.128.64.72"
}
```

### Batch prediction

`POST /predict/batch`

Body example:

```json
{
  "transactions": [
    {
      "transaction_id": "TXN100011",
      "Transaction_Type": "Withdraw",
      "Location": "International",
      "Device_Type": "Mobile",
      "Time_of_Day": "Late Night",
      "Amount_USD": 189.00,
      "User_ID": "USR100002",
      "IP_Address": "45.128.64.72"
    }
  ]
}
```

## Response Format

```json
{
  "transaction_id": "TXN100011",
  "prediction": "fraud",
  "fraud_probability": 0.9998,
  "risk_level": "critical",
  "confidence": 0.9998,
  "model_version": "1.0.0"
}
```

## Risk Levels

| Risk Level | Fraud Probability Range |
|---|---|
| low | 0.00 – 0.24 |
| medium | 0.25 – 0.49 |
| high | 0.50 – 0.74 |
| critical | 0.75 – 1.00 |

## Frontend dropdowns

- `Transaction_Type`: `Bank Transfer`, `Payment`, `Withdraw`, `Deposit`
- `Location`: `Domestic`, `International`, `High-Risk Country`
- `Device_Type`: `Mobile`, `Desktop`, `Tablet`, `Unknown Device`
- `Time_of_Day`: `Business Hours`, `Evening`, `Late Night`
