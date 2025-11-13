"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""

import joblib
import pandas as pd
from sklearn.base import BaseEstimator


def load_model(model_path: str) -> BaseEstimator:
    model = joblib.load(model_path)
    return model


def predict(model: BaseEstimator, x: pd.DataFrame) -> pd.Series:
    y_pred = model.predict(x)
    return pd.Series(y_pred)


def predict_proba(model: BaseEstimator, x: pd.DataFrame) -> pd.Series:
    y_proba = model.predict_proba(x)[:, 1]
    return pd.Series(y_proba)
