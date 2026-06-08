import os
import sys
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.utils.logger import logging
from src.utils.exception import CustomException
from src.data.data_ingestion import DataIngestion
class DataPreprocessing:

    def __init__(self):

        self.artifact_dir = "artifacts"

        os.makedirs(
            self.artifact_dir,
            exist_ok=True
        )
    def remove_duplicates(self, df):

        before = len(df)

        df = df.drop_duplicates()

        after = len(df)

        logging.info(
            f"Removed {before-after} duplicates"
        )

        return df
    def split_features_target(self, df):

        X = df.drop(
            "Class",
            axis=1
        )

        y = df["Class"]

        return X, y
    def scale_amount(self, X):

        scaler = StandardScaler()

        X["Amount"] = scaler.fit_transform(
            X[["Amount"]]
        )

        scaler_path = (
            f"{self.artifact_dir}/scaler.pkl"
        )

        joblib.dump(
            scaler,
            scaler_path
        )

        return X
    def split_data(self, X, y):

        return train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    def preprocess(self, df):

        df = self.remove_duplicates(df)

        X, y = self.split_features_target(df)

        X = self.scale_amount(X)

        return self.split_data(X, y)
if __name__ == "__main__":

    ingestion = DataIngestion()

    df = ingestion.load_data()

    preprocessing = DataPreprocessing()

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = preprocessing.preprocess(df)

    print(
        "Train Shape:",
        X_train.shape
    )

    print(
        "Test Shape:",
        X_test.shape
    )