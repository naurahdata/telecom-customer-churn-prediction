"""
Prétraitement des données clients télécoms.

Projet : Telecom Customer Churn Prediction
Auteur : MIETE EXAUCÉ AYMAR
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from config import (
    DATA_PATH,
    PROCESSED_DATA_PATH,
    MODEL_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TARGET
)


def load_data():
    """Charge les données originales."""

    return pd.read_csv(DATA_PATH)


def clean_data(df):
    """Nettoie et valide les données."""

    data = df.copy()

    data = data.drop_duplicates()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    mask = (
        data["TotalCharges"].isna()
        & data["tenure"].eq(0)
    )

    data.loc[mask, "TotalCharges"] = 0.0

    if data.isna().any().any():
        raise ValueError("Valeurs manquantes restantes.")

    if not data["customerID"].is_unique:
        raise ValueError("Identifiants dupliqués.")

    if set(data[TARGET].unique()) != {"Yes", "No"}:
        raise ValueError("Variable cible invalide.")

    numeric_cols = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    if (data[numeric_cols] < 0).any().any():
        raise ValueError("Valeurs numériques négatives.")

    if not data["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Variable SeniorCitizen invalide.")

    return data


def split_data(df):
    """Sépare les variables et les ensembles de données."""

    X = df.drop(columns=["customerID", TARGET])

    y = df[TARGET].map({
        "No": 0,
        "Yes": 1
    }).astype(int)

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


def build_preprocessor(X):
    """Construit le pipeline de transformation."""

    numeric_features = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])


def save_artifacts(df, preprocessor):
    """Sauvegarde les données et le préprocesseur."""

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    preprocessor_path = MODEL_DIR / "preprocessor.joblib"

    joblib.dump(preprocessor, preprocessor_path)

    return preprocessor_path


def main():
    print("Début du prétraitement")

    df = load_data()

    print("Dimensions originales :", df.shape)

    df_clean = clean_data(df)

    print("Dimensions après nettoyage :", df_clean.shape)

    X_train, X_test, y_train, y_test = split_data(df_clean)

    preprocessor = build_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_test_processed).all()

    assert X_train_processed.shape[1] == X_test_processed.shape[1]

    preprocessor_path = save_artifacts(
        df_clean,
        preprocessor
    )

    print("Entraînement :", X_train_processed.shape)
    print("Test :", X_test_processed.shape)

    print("Dataset sauvegardé :", PROCESSED_DATA_PATH)
    print("Préprocesseur sauvegardé :", preprocessor_path)

    print("Prétraitement terminé avec succès.")


if __name__ == "__main__":
    main()