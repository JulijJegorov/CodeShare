"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""

import pandas as pd
from loguru import logger
from fastapi import FastAPI
from pydantic import BaseModel
from src.config import FEATURES
from src.inference import load_model, predict, predict_proba
from src.config import MODEL_PATH

app = FastAPI()

MODEL = load_model(MODEL_PATH)


class InputData(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/predict")
async def make_prediction(input_data: InputData):
    input_frame = pd.DataFrame.from_dict(input_data.dict(), orient='index').T[FEATURES]
    prediction = predict(MODEL, input_frame)
    return {"prediction": str(prediction[0])}


@app.post("/predict_proba")
async def make_prediction_proba(input_data: InputData):
    input_frame = pd.DataFrame.from_dict(input_data.dict(), orient='index').T[FEATURES]
    prediction_proba = predict_proba(MODEL, input_frame)
    return {"prediction_proba": str(prediction_proba[0])}
