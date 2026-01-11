"""
Training utilities for the House Prices Capstone Project.
Trains all models using a shared preprocessing pipeline.
"""

from sklearn.pipeline import Pipeline


def train_models(models: dict, preprocessor, X_train, y_train) -> dict:
    """
    Train all models using a shared preprocessing transformer.

    Parameters
    ----------
    models : dict
        Dictionary of sklearn model instances (untrained).
    preprocessor : ColumnTransformer
        Preprocessing transformer returned by build_preprocessor().
    X_train : pd.DataFrame
        Training features (raw).
    y_train : pd.Series
        Training target.

    Returns
    -------
    dict
        Dictionary of trained models.
    """

    trained = {}

    for name, model in models.items():
        print(f" → Training {name}...")

        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)
        trained[name] = pipe

    return trained

