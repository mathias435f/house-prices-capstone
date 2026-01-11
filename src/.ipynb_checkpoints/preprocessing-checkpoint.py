import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def build_preprocessor(df):
    """
    Build the preprocessing pipeline and return:
    - preprocessor (ColumnTransformer)
    - X_train, X_valid
    - y_train, y_valid
    """

    # -----------------------------
    # 1. Separate target variable
    # -----------------------------
    y = df["SalePrice"]
    X = df.drop(columns=["SalePrice"])

    # -----------------------------
    # 2. Identify column types
    # -----------------------------
    categorical_cols = X.select_dtypes(include=["object"]).columns
    numerical_cols = X.select_dtypes(exclude=["object"]).columns

    # -----------------------------
    # 3. Define transformers
    # -----------------------------
    numeric_transformer = SimpleImputer(strategy="median")

    categorical_transformer = ColumnTransformer(
        transformers=[
            ("cat_imputer", SimpleImputer(strategy="most_frequent"), categorical_cols),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False
    )

    # -----------------------------
    # 4. Full preprocessing: imput + encoding
    # -----------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        verbose_feature_names_out=False
    )

    # -----------------------------
    # 5. Train / Valid split
    # -----------------------------
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return preprocessor, X_train, X_valid, y_train, y_valid
