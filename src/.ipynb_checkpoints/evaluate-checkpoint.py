"""
Evaluation module for the House Prices Capstone Project.

This module:
- evaluates all trained models on the validation set
- builds a comparison table (RMSE, MAE, R2)
- provides plotting utilities to compare models
  and visualize feature importances of the Random Forest.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_all_models(models_dict, X_valid, y_valid):
    """
    Evaluate all trained models and return a comparison table.

    Parameters
    ----------
    models_dict : dict
        Dictionary {model_name: fitted_sklearn_model}.
    X_valid : array-like
        Validation features (already preprocessed if needed).
    y_valid : array-like
        Validation targets.

    Returns
    -------
    pd.DataFrame
        Table with columns: Model, RMSE, MAE, R2.
    """
    rows = []

    for name, model in models_dict.items():
        try:
            y_pred = model.predict(X_valid)

            rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
            mae = mean_absolute_error(y_valid, y_pred)
            r2 = r2_score(y_valid, y_pred)

            rows.append([name, rmse, mae, r2])
        except Exception as e:
            print(f" Could not evaluate model '{name}': {e}")

    df_metrics = pd.DataFrame(rows, columns=["Model", "RMSE", "MAE", "R2"])
    df_metrics.set_index("Model", inplace=True)
    return df_metrics


def plot_model_comparison(df_metrics: pd.DataFrame):
    """
    Plot bar charts comparing RMSE, MAE and R² across models.

    Parameters
    ----------
    df_metrics : pd.DataFrame
        Output of `evaluate_all_models`, indexed by model name.
    """
    if df_metrics.empty:
        print("No metrics to plot.")
        return

    # Ensure models are on the x-axis
    models = df_metrics.index.tolist()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # RMSE
    axes[0].bar(models, df_metrics["RMSE"])
    axes[0].set_title("RMSE Comparison")
    axes[0].set_ylabel("RMSE")

    # MAE
    axes[1].bar(models, df_metrics["MAE"])
    axes[1].set_title("MAE Comparison")
    axes[1].set_ylabel("MAE")

    # R²
    axes[2].bar(models, df_metrics["R2"])
    axes[2].set_title("R² Comparison")
    axes[2].set_ylabel("R²")

    # Rotate labels at the bottom for all charts
    for ax in axes:
        plt.sca(ax)
        plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    plt.show()


def plot_feature_importance(preprocessor, rf_model, top_k: int = 20):
    """
    Plot the top-k feature importances of a fitted Random Forest model.

    Parameters
    ----------
    preprocessor :
        Preprocessing pipeline (not strictly used here, but kept
        for compatibility and future extensions).
    rf_model :
        Fitted RandomForestRegressor.
    top_k : int
        Number of most important features to display.
    """
    if not hasattr(rf_model, "feature_importances_"):
        print("The provided model has no `feature_importances_` attribute.")
        return

    importances = rf_model.feature_importances_
    n_features = importances.shape[0]

    # Indices of features sorted by importance (descending)
    idx = np.argsort(importances)[::-1][: min(top_k, n_features)]

    # Generic feature names (we do not reconstruct original column names here)
    feature_names = [f"Feature {i}" for i in idx]
    sorted_importances = importances[idx]

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(idx)), sorted_importances)
    plt.yticks(range(len(idx)), feature_names)
    plt.gca().invert_yaxis()
    plt.xlabel("Importance")
    plt.title(f"Top {len(idx)} Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.show()
