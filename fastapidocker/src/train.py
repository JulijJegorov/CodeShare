import joblib

import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator


def train_model(x_train, y_train) -> BaseEstimator:
    model_pipeline = Pipeline([('scaler', StandardScaler()),
                         ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))])
    model_pipeline.fit(x_train, y_train)
    return model_pipeline


def save_model(model: BaseEstimator, model_path: str) -> None:
    joblib.dump(model, model_path)


def train_pipeline(x_train, y_train, model_path: str) -> None:
    trained_model = train_model(x_train, y_train)
    save_model(trained_model, model_path)
