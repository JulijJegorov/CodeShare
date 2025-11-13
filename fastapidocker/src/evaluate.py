"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""

import pandas as pd
from src.inference import predict, predict_proba
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import BaseEstimator


def precision(model: BaseEstimator, x: pd.DataFrame, y: pd.Series):
    y_pred = predict(model, x)
    return precision_score(y, y_pred)


def recall(model: BaseEstimator, x: pd.DataFrame, y: pd.Series):
    y_pred = predict(model, x)
    return recall_score(y, y_pred)


def f1(model: BaseEstimator, x: pd.DataFrame, y: pd.Series):
    y_pred = predict(model, x)
    return f1_score(y, y_pred)


def roc_auc(model: BaseEstimator, x: pd.DataFrame, y: pd.Series):
    y_pred = predict_proba(model, x)
    return roc_auc_score(y, y_pred)
