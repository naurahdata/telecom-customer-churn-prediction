"""
Machine Learning - DeepGroupe3
Prédiction du désabonnement des clients télécoms.

La configuration centrale est importée depuis src/config.py.
Le script utilise le fichier prétraité s'il existe, sinon le dataset brut.
Exécution depuis la racine du projet :
    uv run python src/machine_learning.py
"""

import json
import sys
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pathlib import Path

# ---------------------------------------------------------------------
# 1. Import de la configuration centrale
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config  # noqa: E402


# Les chemins principaux viennent exclusivement de config.py.
ROOT = config.ROOT
DATA_PATH = config.DATA_PATH
PROCESSED_DATA_PATH = config.PROCESSED_DATA_PATH
MODEL_DIR = config.MODEL_DIR
REPORTS_DIR = config.REPORTS_DIR
TARGET = config.TARGET
RANDOM_STATE = config.RANDOM_STATE
TEST_SIZE = config.TEST_SIZE

# Sous-dossiers propres aux résultats Machine Learning.
ML_REPORTS_DIR = REPORTS_DIR / "rapports_machine_learning"
ML_FIGURES_DIR = ML_REPORTS_DIR / "figures"
ML_TABLES_DIR = ML_REPORTS_DIR / "tables"

for directory in (MODEL_DIR, ML_FIGURES_DIR, ML_TABLES_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# 2. Chargement des données
# ---------------------------------------------------------------------

def load_data():
    """Recherche automatiquement un CSV prétraité, quel que soit son nom."""

    processed_dir = PROCESSED_DATA_PATH.parent
    processed_files = sorted(processed_dir.glob("*.csv"))

    if processed_files:
        data_path = processed_files[0]
        print(f"Dataset prétraité détecté : {data_path.name}")
    else:
        data_path = DATA_PATH
        print("Aucun dataset prétraité trouvé. Chargement des données brutes.")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {data_path}\n"
            "Vérifie le dossier des données."
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(
            f"La colonne cible '{TARGET}' est absente du dataset. "
            f"Colonnes disponibles : {df.columns.tolist()}"
        )

    print(f"Dataset chargé : {data_path}")
    print(f"Dimensions initiales : {df.shape}")
    return df



# ---------------------------------------------------------------------
# 3. Préparation de la cible et des variables explicatives
# ---------------------------------------------------------------------

def prepare_data(df):
    """Sépare X et y et effectue les corrections indispensables."""
    data = df.copy()

    # Nettoyage de TotalCharges lorsqu'elle est présente dans le dataset brut.
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"].replace(r"^\s*$", np.nan, regex=True),
            errors="coerce",
        )

    # Conversion de la cible Yes/No en 1/0.
    # Conversion de la cible en valeurs numériques
    target_values = data[TARGET].astype(str).str.strip().str.lower()

    target_mapping = {
        "no": 0,
        "yes": 1,
        "non": 0,
        "oui": 1,
        "false": 0,
        "true": 1,
    }

    mapped_target = target_values.map(target_mapping)

    if mapped_target.isna().any():
        raise ValueError(
            f"Valeurs inattendues dans la cible {TARGET} : "
            f"{target_values.unique().tolist()}"
        )

    data[TARGET] = mapped_target.astype(int)
    # customerID est un identifiant, il ne doit pas servir de variable prédictive.
    columns_to_drop = [col for col in ("customerID", "CustomerID") if col in data.columns]
    data = data.drop(columns=columns_to_drop)

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            f"Le problème attendu est une classification binaire. "
            f"Valeurs trouvées dans {TARGET} : {sorted(y.unique().tolist())}"
        )

    if X.empty:
        raise ValueError("Aucune variable explicative disponible après préparation.")

    return X, y


# ---------------------------------------------------------------------
# 4. Construction du prétraitement scikit-learn
# ---------------------------------------------------------------------

def build_preprocessor(X):
    """Prépare automatiquement les colonnes numériques et catégorielles."""
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    print(f"Variables numériques : {len(numeric_features)}")
    print(f"Variables catégorielles : {len(categorical_features)}")

    return preprocessor


# ---------------------------------------------------------------------
# 5. Entraînement et évaluation
# ---------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test):
    """Calcule les métriques et sauvegarde les résultats du modèle."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    print(f"\n{'=' * 58}")
    print(f"RÉSULTATS : {name}")
    print(f"{'=' * 58}")
    for metric_name, value in metrics.items():
        print(f"{metric_name:<12}: {value:.4f}")

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, zero_division=0))

    # Matrice de confusion.
    cm = confusion_matrix(y_test, predictions)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non résilié", "Résilié"],
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Matrice de confusion - {name}")
    fig.tight_layout()
    fig.savefig(ML_FIGURES_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Courbe ROC.
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, probabilities, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Référence aléatoire")
    ax.set_title(f"Courbe ROC - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ML_FIGURES_DIR / f"roc_{name.lower().replace(' ', '_')}.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Rapport détaillé.
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        ML_TABLES_DIR / f"classification_report_{name.lower().replace(' ', '_')}.csv",
        index=True,
    )

    return metrics


def main():
    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nTaille entraînement : {X_train.shape}")
    print(f"Taille test         : {X_test.shape}")

    models = {
        "Régression logistique": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    all_metrics = {}

    for name, estimator in models.items():
        # Un préprocesseur indépendant est créé pour chaque pipeline.
        pipeline = Pipeline(
            steps=[
                ("preprocessing", build_preprocessor(X_train)),
                ("model", estimator),
            ]
        )

        print(f"\nEntraînement : {name} ...")
        pipeline.fit(X_train, y_train)

        all_metrics[name] = evaluate_model(name, pipeline, X_test, y_test)

        model_filename = (
            "logistic_regression.joblib"
            if name == "Régression logistique"
            else "random_forest.joblib"
        )
        model_path = MODEL_DIR / model_filename
        joblib.dump(pipeline, model_path)
        print(f"Modèle sauvegardé : {model_path}")

    # Tableau comparatif.
    comparison = pd.DataFrame(all_metrics).T
    comparison.index.name = "Modèle"
    comparison.to_csv(ML_TABLES_DIR / "comparaison_modeles.csv")

    # Graphique comparatif des métriques.
    fig, ax = plt.subplots(figsize=(10, 6))
    comparison.plot(kind="bar", ax=ax)
    ax.set_title("Comparaison des performances des modèles")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ML_FIGURES_DIR / "comparaison_modeles.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Résultats JSON.
    results = {
        "date_execution": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(PROCESSED_DATA_PATH if PROCESSED_DATA_PATH.exists() else DATA_PATH),
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "nombre_observations": int(len(df)),
        "nombre_variables": int(X.shape[1]),
        "metriques": all_metrics,
    }

    with open(ML_REPORTS_DIR / "metriques.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("\nTraitement terminé.")
    print(f"Modèles : {MODEL_DIR}")
    print(f"Rapports : {ML_REPORTS_DIR}")


if __name__ == "__main__":
    main()
