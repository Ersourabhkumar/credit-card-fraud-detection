import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from src.data.data_ingestion import DataIngestion
from src.features.data_preprocessing import DataPreprocessing
from src.features.smote_balancing import DataBalancing
ingestion = DataIngestion()

df = ingestion.load_data()

preprocessing = DataPreprocessing()

X_train, X_test, y_train, y_test = (
    preprocessing.preprocess(df)
)

balancing = DataBalancing()

X_train_smote, y_train_smote = (
    balancing.apply_smote(
        X_train,
        y_train
    )
)
param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [10, 20],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2]
}
rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

grid = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    scoring="precision",

    cv=3,

    verbose=2,

    n_jobs=-1
)

grid.fit(
    X_train_smote,
    y_train_smote
)
print("\nBest Parameters")

print(grid.best_params_)

print("\nBest Precision")

print(grid.best_score_)
joblib.dump(
    grid.best_estimator_,
    "artifacts/model_tuned.pkl"
)