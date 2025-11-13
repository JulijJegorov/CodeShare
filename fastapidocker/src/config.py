"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""
import os
from pathlib import Path

# Get the directory where this config file is located
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = str(BASE_DIR / "data" / "heart.csv")
MODEL_PATH = str(BASE_DIR / "models" / "model.joblib")

FEATURES = [
    "age", "sex", "cp", "trestbps",
    "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal"
]