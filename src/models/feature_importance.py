import pandas as pd
import joblib

model = joblib.load(
    "artifacts/model_tuned.pkl"
)

importance = model.feature_importances_

features = [
    "Time",
    *[f"V{i}" for i in range(1,29)],
    "Amount"
]

importance_df = pd.DataFrame({

    "Feature": features,

    "Importance": importance
})

importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
)

print(
    importance_df.head(10)
)