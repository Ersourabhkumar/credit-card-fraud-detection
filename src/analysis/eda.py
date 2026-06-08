import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

from src.utils.logger import logging
from src.utils.exception import CustomException

from src.data.data_ingestion import DataIngestion
class EDA:

    def __init__(self):

        self.report_dir = "reports/plots"

        os.makedirs(
            self.report_dir,
            exist_ok=True
        )
    def dataset_summary(self, df):

        print("\nDataset Shape")
        print(df.shape)

        print("\nColumns")
        print(df.columns.tolist())

        print("\nData Types")
        print(df.dtypes)
    def fraud_analysis(self, df):

        class_counts = df["Class"].value_counts()

        fraud_percentage = (
            df["Class"].sum()
            / len(df)
            ) * 100

        print("\nClass Counts")

        print(class_counts)

        print(
            f"\nFraud Percentage: "
            f"{fraud_percentage:.4f}%"
            )
    def amount_analysis(self, df):

        print("\nAmount Statistics")

        print(
        df["Amount"].describe()
        )
    def fraud_plot(self, df):

        plt.figure(figsize=(6,4))

        df["Class"].value_counts().plot(
            kind="bar"
        )

        plt.title(
            "Fraud vs Non-Fraud"
        )

        plt.xlabel("Class")

        plt.ylabel(
            "Transaction Count"
        )

        plt.tight_layout()

        plot_path = (
            f"{self.report_dir}/fraud_distribution.png"
        )

        plt.savefig(plot_path)

        plt.close()

        print(f"Saved: {plot_path}")
    def amount_plot(self, df):

        plt.figure(figsize=(8,4))

        plt.hist(
            df["Amount"],
            bins=50
        )

        plt.title(
            "Transaction Amount Distribution"
        )

        plt.xlabel("Amount")

        plt.ylabel("Frequency")

        plt.tight_layout()

        plot_path = (
            f"{self.report_dir}/amount_distribution.png"
        )

        plt.savefig(plot_path)

        plt.close()

        print(f"Saved: {plot_path}")
    def correlation_matrix(self, df):

        corr = df.corr()

        plt.figure(figsize=(12,10))

        plt.imshow(
            corr,
            aspect="auto"
        )

        plt.colorbar()

        plt.title(
            "Correlation Matrix"
        )

        plt.tight_layout()

        plot_path = (
            f"{self.report_dir}/correlation_matrix.png"
        )

        plt.savefig(plot_path)

        plt.close()

        print(
            f"Saved: {plot_path}"
        )
    def fraud_vs_amount(self, df):

        print("\nAverage Amount by Class")

        print(
            df.groupby("Class")["Amount"].mean()
        )   
    def duplicate_analysis(self, df):

        duplicates = df.duplicated().sum()

        print(
            f"\nDuplicate Rows: {duplicates}"
        )
if __name__ == "__main__":

    ingestion = DataIngestion()

    df = ingestion.load_data()

    eda = EDA()

    eda.dataset_summary(df)

    eda.fraud_analysis(df)
    eda.amount_analysis(df)
    eda.fraud_plot(df)
    eda.amount_plot(df)
    eda.correlation_matrix(df)
    eda.fraud_vs_amount(df)
    eda.duplicate_analysis(df)