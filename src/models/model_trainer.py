import os
import sys
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.utils.logger import logging
from src.utils.exception import CustomException

from src.data.data_ingestion import DataIngestion
from src.features.data_preprocessing import DataPreprocessing
from src.features.smote_balancing import DataBalancing
class ModelTrainer:

    def __init__(self):

        self.artifact_dir = "artifacts"

        os.makedirs(
            self.artifact_dir,
            exist_ok=True
        )
    def evaluate_model(
        self,
        model,
        X_test,
        y_test
    ):

        y_pred = model.predict(X_test)

        precision = precision_score(
            y_test,
            y_pred
        )

        recall = recall_score(
            y_test,
            y_pred
        )

        f1 = f1_score(
            y_test,
            y_pred
        )

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        report = classification_report(
            y_test,
            y_pred
        )

        print("\nPrecision:", precision)

        print("Recall:", recall)

        print("F1 Score:", f1)

        print("\nConfusion Matrix")

        print(cm)

        print("\nClassification Report")

        print(report)

        with open(
            "reports/model_report.txt",
            "w"
        ) as f:

            f.write(report)

        return precision
    def train_logistic_regression(
        self,
        X_train,
        y_train
    ):

        model = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

        model.fit(
            X_train,
            y_train
        )

        return model
    def train_random_forest(
        self,
        X_train,
        y_train
    ):

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train,
            y_train
        )

        return model
    def save_model(
        self,
        model,
        model_name
    ):

        model_path = (
            f"{self.artifact_dir}/{model_name}"
        )

        joblib.dump(
            model,
            model_path
        )

        print(
            f"Saved: {model_path}"
        )
if __name__ == "__main__":

    try:

        ingestion = DataIngestion()

        df = ingestion.load_data()

        preprocessing = DataPreprocessing()

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = preprocessing.preprocess(df)

        balancing = DataBalancing()

        (
            X_train_smote,
            y_train_smote
        ) = balancing.apply_smote(
            X_train,
            y_train
        )

        trainer = ModelTrainer()

        print(
            "\n===== Logistic Regression ====="
        )

        lr_model = (
            trainer.train_logistic_regression(
                X_train_smote,
                y_train_smote
            )
        )

        lr_precision = (
            trainer.evaluate_model(
                lr_model,
                X_test,
                y_test
            )
        )

        print(
            "\n===== Random Forest ====="
        )

        rf_model = (
            trainer.train_random_forest(
                X_train_smote,
                y_train_smote
            )
        )

        rf_precision = (
            trainer.evaluate_model(
                rf_model,
                X_test,
                y_test
            )
        )

        if rf_precision > lr_precision:

            trainer.save_model(
                rf_model,
                "model.pkl"
            )

            print(
                "\nRandom Forest Selected"
            )

        else:

            trainer.save_model(
                lr_model,
                "model.pkl"
            )

            print(
                "\nLogistic Regression Selected"
            )

    except Exception as e:

        raise CustomException(
            e,
            sys
        )