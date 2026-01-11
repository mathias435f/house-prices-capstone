
"""
Hyperparameter tuning using GridSearchCV for the Capstone Project.

This module runs GridSearchCV on both Decision Tree and Random Forest
models using a preprocessing + encoding pipeline, and returns the best
models and their performance scores.
"""

import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from data_loading import load_data
from preprocessing import preprocess_data
from models import get_decision_tree, get_random_forest


def prepare_features(df):
    """Split features and target variable."""
    y = df["SalePrice"]
    X = df.drop(columns=["SalePrice"])
    return X, y


def build_preprocessor(X):
    """Create a ColumnTransformer to encode categorical variables."""
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ],
        remainder="passthrough"
    )
    return preprocessor


def run_gridsearch(train_csv_path="../data/train.csv"):
    """Run GridSearchCV for Decision Tree and Random Forest models."""

    # 1. Load and preprocess dataset
    df = load_data(train_csv_path)
    df_clean = preprocess_data(df)
    X, y = prepare_features(df_clean)

    # 2. Preprocessor
    preprocessor = build_preprocessor(X)

    # 3. Train/validation split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Pipeline for Decision Tree
    dt_pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", get_decision_tree())
    ])

    dt_param_grid = {
        "model__max_depth": [None, 5, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4]
    }

    dt_search = GridSearchCV(
        dt_pipeline,
        dt_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1
    )
    dt_search.fit(X_train, y_train)

    # 5. Pipeline for Random Forest
    rf_pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", get_random_forest())
    ])

    rf_param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }

    rf_search = GridSearchCV(
        rf_pipeline,
        rf_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1
    )
    rf_search.fit(X_train, y_train)

    # 6. Results dictionary
    return {
        "best_decision_tree": dt_search.best_estimator_,
        "best_dt_params": dt_search.best_params_,
        "best_dt_score": -dt_search.best_score_,
        "best_random_forest": rf_search.best_estimator_,
        "best_rf_params": rf_search.best_params_,
        "best_rf_score": -rf_search.best_score_,
    }


if __name__ == "__main__":
    results = run_gridsearch()
    print("Best Decision Tree RMSE:", results["best_dt_score"])
    print("Best Decision Tree Params:", results["best_dt_params"])
    print("Best Random Forest RMSE:", results["best_rf_score"])
    print("Best Random Forest Params:", results["best_rf_params"])