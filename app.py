from pathlib import Path
from typing import Dict, List, Optional
import os

from dotenv import load_dotenv
load_dotenv()

import joblib
import pandas as pd
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
MODEL_VERSION = "1.0.0"

FEATURE_COLUMNS = [
    "Transaction_Type",
    "Location",
    "Device_Type",
    "Time_of_Day",
    "Amount_USD",
    "IP_First_Octet",
    "User_Txn_Count",
]

app = FastAPI(title="Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    transaction_id: Optional[str] = Field(None, example="TXN100001")
    Transaction_Type: str = Field(..., example="Payment")
    Location: str = Field(..., example="International")
    Device_Type: str = Field(..., example="Mobile")
    Time_of_Day: str = Field(..., example="Evening")
    Amount_USD: float = Field(..., gt=0, example=125.50)
    User_ID: str = Field(..., example="USR100001")
    IP_Address: str = Field(..., example="203.0.113.15")


class BatchPredictionRequest(BaseModel):
    transactions: List[PredictionRequest] = Field(..., max_items=500)


class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    transaction_id: Optional[str] = None
    prediction: str
    fraud_probability: float
    risk_level: str
    confidence: float
    model_version: str


def derive_features(record: dict) -> dict:
    ip_first_octet = int(str(record["IP_Address"]).split(".")[0])
    return {
        "Transaction_Type": record["Transaction_Type"],
        "Location": record["Location"],
        "Device_Type": record["Device_Type"],
        "Time_of_Day": record["Time_of_Day"],
        "Amount_USD": record["Amount_USD"],
        "IP_First_Octet": ip_first_octet,
        "User_Txn_Count": 1,
    }


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run train_model.py first.")
    return joblib.load(MODEL_PATH)


def get_s3_client():
    session = boto3.Session(region_name=os.getenv("AWS_DEFAULT_REGION"))
    return session.client("s3")


def download_model_from_s3_uri(s3_uri: str) -> None:
    """Download a model file from S3 to `MODEL_PATH`.

    Expects `s3_uri` in the form `s3://bucket/path/to/model.pkl`.
    """
    if not s3_uri.startswith("s3://"):
        raise ValueError("MODEL_S3_URI must start with s3://")

    _, _, path = s3_uri.partition("s3://")
    bucket, _, key = path.partition("/")
    if not bucket or not key:
        raise ValueError("MODEL_S3_URI must be in the form s3://bucket/key")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    s3 = get_s3_client()
    try:
        s3.download_file(bucket, key, str(MODEL_PATH))
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(f"Failed to download model from S3: {exc}") from exc


def download_model_from_s3_bucket_prefix(bucket: str, prefix: str) -> None:
    """Download the latest model file from S3 based on bucket and prefix."""
    if not bucket:
        raise ValueError("S3_MODEL_BUCKET is required when using S3 model loading")
    if not prefix:
        raise ValueError("S3_MODEL_PREFIX is required when using S3 model loading")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    s3 = get_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        objects.extend(page.get("Contents", []))

    if not objects:
        raise RuntimeError(f"No objects found under s3://{bucket}/{prefix}")

    latest_object = max(objects, key=lambda obj: obj["LastModified"])
    key = latest_object["Key"]
    try:
        s3.download_file(bucket, key, str(MODEL_PATH))
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(f"Failed to download model from S3: {exc}") from exc


def get_risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "critical"
    if probability >= 0.50:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def build_response(transaction_id: Optional[str], probability: float) -> PredictionResponse:
    return PredictionResponse(
        transaction_id=transaction_id,
        prediction="fraud" if probability >= 0.5 else "legitimate",
        fraud_probability=float(probability),
        risk_level=get_risk_level(probability),
        confidence=float(probability),
        model_version=MODEL_VERSION,
    )


@app.on_event("startup")
def startup_event():
    s3_bucket = os.getenv("S3_MODEL_BUCKET")
    s3_prefix = os.getenv("S3_MODEL_PREFIX")

    if s3_bucket and s3_prefix:
        try:
            download_model_from_s3_bucket_prefix(s3_bucket, s3_prefix)
        except Exception as exc:
            app.state.model = None
            app.state.model_error = str(exc)
            print(f"Warning: failed to download model from S3 bucket/prefix ({s3_bucket}/{s3_prefix}): {exc}")
    else:
        app.state.model_error = None

    try:
        app.state.model = load_model()
        app.state.model_error = app.state.model_error or None
    except Exception as exc:
        app.state.model = None
        app.state.model_error = str(exc)
        print("Failed to load model on startup:", exc)


@app.get("/health")
def health_check():
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_version": MODEL_VERSION if model_loaded else None,
        "model_error": getattr(app.state, "model_error", None),
    }


@app.get("/model/info")
def model_info():
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "model_version": MODEL_VERSION,
        "model_status": "loaded" if model_loaded else "unloaded",
        "feature_columns": FEATURE_COLUMNS,
        "max_batch_size": 500,
        "prediction_classes": ["legitimate", "fraud"],
        "api_base_url": "http://localhost:8000",
        "model_error": getattr(app.state, "model_error", None),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    model = app.state.model
    payload = pd.DataFrame([derive_features(request.dict())])

    try:
        probability = model.predict_proba(payload)[:, 1][0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return build_response(request.transaction_id, probability)


@app.post("/predict/batch", response_model=List[PredictionResponse])
def batch_predict(request: BatchPredictionRequest):
    model = app.state.model
    payload = pd.DataFrame([derive_features(item.dict()) for item in request.transactions])
    transaction_ids = [item.transaction_id for item in request.transactions]

    try:
        probabilities = model.predict_proba(payload)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return [
        build_response(transaction_ids[i], float(prob))
        for i, prob in enumerate(probabilities)
    ]


@app.post("/batch_predict", include_in_schema=False, response_model=List[PredictionResponse])
def batch_predict_alias(request: BatchPredictionRequest):
    return batch_predict(request)
