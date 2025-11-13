"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""

import pandas as pd
from src.config import DATA_PATH
from sklearn.model_selection import train_test_split


def load_data() -> pd.DataFrame:
    input_data = pd.read_csv(DATA_PATH)
    return input_data


def split_data(input_data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> tuple:
    x = input_data.iloc[:, :-1]
    y = input_data['target']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)
    return x_train, x_test, y_train, y_test


def preprocessing_pipeline() -> tuple:

    input_data = load_data()
    input_data = input_data.drop_duplicates()
    x_train, x_test, y_train, y_test = split_data(input_data)
    return x_train, x_test, y_train, y_test


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = preprocessing_pipeline()
    print(x_train.shape)
    print(x_test.shape)
    print(y_train.shape)
    print(y_test.shape)