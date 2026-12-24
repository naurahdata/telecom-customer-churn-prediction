"""Configuration centrale du projet DeepGroupe3."""

from pathlib import Path

# Racine du projet
ROOT = Path(__file__).resolve().parent.parent

# Chemins des données
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DATA_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "telco_cleaned.csv"

# Chemins des modèles
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"

# Chemins des rapports
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "rapports_exploration" / "figures"

# Application Streamlit
APP_DIR = ROOT / "app"

# Paramètres généraux
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Variable cible
TARGET = "Churn"