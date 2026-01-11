"""
Main entry point for the House Prices Capstone Project.

The script executes the full machine learning pipeline:
1. Load data
2. Preprocess features
3. Train multiple models
4. Evaluate performance
5. Display metrics and visualizations

To run:
    python main.py
"""

# -----------------------------
# 1. IMPORTS
# -----------------------------
import pandas as pd
from src.data_loading import load_data
from src.preprocessing import build_preprocessor
from src.models import build_models
from src.train import train_models
from src.evaluate import (
    evaluate_all_models,
    plot_model_comparison,
    plot_feature_importance,
)


# -----------------------------
# 2. MAIN PIPELINE
# -----------------------------
def main():
    print("\nStarting House Prices Pipeline...\n")

    # ---- Load raw data ----
    print("Loading dataset...")
    df = load_data()
    print(f"  -> Loaded {df.shape[0]} rows and {df.shape[1]} columns.\n")

    # ---- Build preprocessing pipeline ----
    print("Preparing preprocessing pipeline...")
    preprocessor, X_train, X_valid, y_train, y_valid = build_preprocessor(df)
    print("  -> Preprocessing pipeline ready.\n")

    # ---- Build model dictionary ----
    print("Initializing models...")
    models = build_models()
    print(f"  -> {len(models)} models initialized.\n")

    # ---- Train all models ----
    print("Training models...")
    trained_models = train_models(models, preprocessor, X_train, y_train)
    print("  -> Training completed.\n")

    # ---- Evaluate models ----
    print("Evaluating models...")
    results = evaluate_all_models(trained_models, X_valid, y_valid)
    print("\n=== MODEL PERFORMANCE METRICS ===")
    print(results)
    print()

    # ---- Plot comparison ----
    print("Creating model comparison plots...")
    plot_model_comparison(results)

    # ---- Feature importances (Random Forest only, if possible) ----
    print("Computing Random Forest feature importances...")

    rf_model = trained_models.get("random_forest")

    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        # On ne trace les importances que si le modèle le permet vraiment
        plot_feature_importance(preprocessor, rf_model, top_k=20)
    else:
        # Message propre si ce n'est pas possible (par ex. Pipeline sklearn)
        print(
            "Skipping feature-importance plot: the 'random_forest' model "
            "has no 'feature_importances_' attribute."
        )
    # ----- Price predictions on validation set -----
    print("Generating house price predictions on the validation set...")

    # Create a DataFrame with the true target values
    predictions_df = pd.DataFrame({
        "SalePrice_true": y_valid.reset_index(drop=True)
    })

    # Add one prediction column per model
    for name, model in trained_models.items():
        # name is something like "linear_regression", "decision_tree", "random_forest"
        try:
            y_pred = model.predict(X_valid)
            col_name = f"{name}_pred"
            predictions_df[col_name] = y_pred
        except Exception as e:
            print(f"⚠️ Could not compute predictions for model '{name}': {e}")

    # (Optionnel) calculer l’erreur absolue du meilleur modèle (Random Forest ici)
    if "random_forest_pred" in predictions_df.columns:
        predictions_df["rf_abs_error"] = (
            (predictions_df["SalePrice_true"] - predictions_df["random_forest_pred"])
            .abs()
        )

    # Save predictions to CSV so we can explore them in the notebook
    output_path = "data/validation_predictions.csv"
    predictions_df.to_csv(output_path, index=False)
    print(f"→ Saved validation predictions to '{output_path}'.\n")

        
    print("\nPipeline completed successfully.\n")


# -----------------------------
# 3. SCRIPT ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    main()
