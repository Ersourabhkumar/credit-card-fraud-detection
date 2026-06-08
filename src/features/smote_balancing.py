import sys

from imblearn.over_sampling import SMOTE

from src.utils.logger import logging
from src.utils.exception import CustomException

from src.data.data_ingestion import DataIngestion
from src.features.data_preprocessing import DataPreprocessing
class DataBalancing:

    def __init__(self):

        self.smote = SMOTE(
            random_state=42
        )
    def apply_smote(
        self,
        X_train,
        y_train
    ):

        try:

            logging.info(
                "Applying SMOTE"
            )

            X_train_smote, y_train_smote = (
                self.smote.fit_resample(
                    X_train,
                    y_train
                )
            )

            logging.info(
                "SMOTE completed"
            )

            return (
                X_train_smote,
                y_train_smote
            )

        except Exception as e:

            raise CustomException(
                e,
                sys
            )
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
        "\nBefore SMOTE"
    )

    print(
        y_train.value_counts()
    )

    balancing = DataBalancing()

    (
        X_train_smote,
        y_train_smote
    ) = balancing.apply_smote(
        X_train,
        y_train
    )

    print(
        "\nAfter SMOTE"
    )

    print(
        y_train_smote.value_counts()
    )