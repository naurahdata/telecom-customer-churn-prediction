# Prédiction du désabonnement des clients télécoms

## Présentation du projet

Ce projet consiste à développer des modèles de Machine Learning et de Deep Learning capables de prédire si un client d'une entreprise de télécommunications risque de se désabonner.

Une application Streamlit sera développée pour présenter les résultats et permettre de tester les prédictions.

## Technologies utilisées

- Python
- UV
- Pandas et NumPy
- Matplotlib et Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Jupyter Notebook

## Structure du projet

```text
telecom-customer-churn-prediction/
│
├── data/
├── notebooks/
├── src/
├── models/
├── app/
├── reports/
│   └── figures/
│
├── pyproject.toml
├── uv.lock
├── README.md
└── .gitignore
```

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/naurahdata/telecom-customer-churn-prediction.git
```

Entrer dans le projet :

```bash
cd telecom-customer-churn-prediction
```

Installer les dépendances :

```bash
uv sync
```

## Lancer l'application Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

## Objectifs

1. Explorer les données.
2. Analyser les caractéristiques des clients.
3. Préparer les données.
4. Développer des modèles Machine Learning.
5. Développer un modèle Deep Learning.
6. Comparer les performances.
7. Présenter les résultats avec Streamlit.