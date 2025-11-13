"""
    Author: julij
    Date: 10/11/2025
    Description: 
"""

import os
import sys
from loguru import logger
from src.train import train_pipeline
from src.evaluate import precision, accuracy, recall, roc_auc
from src.inference import load_model
from src.config import MODEL_PATH
from src.preprocessing import preprocessing_pipeline


def main():
    """
    Main function to run the machine learning pipeline.
    """
    logger.info("=========================================")
    logger.info("Starting the machine learning pipeline...")
    logger.info("Setting up model paths and params...")

    logger.info("Running preprocessing pipeline...")
    x_train, x_test, y_train, y_test = preprocessing_pipeline()

    logger.info("Training the model...")
    train_pipeline(x_train, y_train, MODEL_PATH)

    logger.info("Model training completed. Saving the model...")
    model_loaded = load_model(MODEL_PATH)

    logger.info("Model loaded successfully. Evaluating the model...")

    precision_score = precision(model_loaded, x_test, y_test)
    logger.info(f"Model precision : {precision_score:.2f}")

    accuracy_score = accuracy(model_loaded, x_test, y_test)
    logger.info(f"Model accuracy : {accuracy_score:.2f}")

    recall_score = recall(model_loaded, x_test, y_test)
    logger.info(f"Model recall : {recall_score:.2f}")

    roc_auc_score = roc_auc(model_loaded, x_test, y_test)
    logger.info(f"Model ROC AUC : {roc_auc_score:.2f}")

    logger.info("Model evaluation completed.")
    logger.info("Pipeline finished successfully.")


if __name__ == "__main__":
    main()

