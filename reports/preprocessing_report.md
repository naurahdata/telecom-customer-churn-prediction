# Rapport de prétraitement des données

**Projet :** Telecom Customer Churn Prediction

**Responsable :** MIETE EXAUCÉ AYMAR

**Date :** 2 janvier 2027

## 1. Objectif

Préparer les données destinées aux modèles de
Machine Learning et de Deep Learning, en garantissant
leur qualité et la reproductibilité des transformations.

## 2. Diagnostic initial

La base contient 7 043 observations et 21 variables.

Le diagnostic a identifié 11 chaînes vides dans
TotalCharges, aucun doublon et aucun identifiant
client dupliqué.

## 3. Nettoyage

Les 11 observations concernées correspondent à des
clients dont l'ancienneté est égale à zéro.

Une imputation par zéro a été retenue sous
l'hypothèse que ces clients n'ont pas encore
accumulé de frais totaux.

TotalCharges a ensuite été convertie en float64.

Toutes les observations ont été conservées.

## 4. Préparation des variables

L'identifiant customerID est exclu des prédictions.

La variable cible Churn est encodée en 0 pour No
et 1 pour Yes lors de la préparation des modèles.

Les variables catégorielles sont transformées
avec OneHotEncoder.

Les variables numériques sont standardisées
avec StandardScaler.

## 5. Séparation des données

La séparation est stratifiée avec une proportion
de 80 % pour l'entraînement et 20 % pour le test.

Le paramètre random_state est fixé à 42.

Le pipeline est ajusté uniquement sur les données
d'entraînement afin de prévenir les fuites de données.

## 6. Résultats

Observations originales : 7 043

Observations conservées : 7 043

Valeurs manquantes restantes : 0

Variables explicatives initiales : 19

Variables après transformation : 45

Ensemble d'entraînement : 5 634 observations

Ensemble de test : 1 409 observations

## 7. Livrables

src/preprocessing.py

notebooks/02_preprocessing.ipynb

data/processed/telco_cleaned.csv

models/preprocessor.joblib

reports/preprocessing_report.md

## 8. Validation

Le dataset nettoyé et le préprocesseur sauvegardé
ont été rechargés et vérifiés avec succès.

Les tests d'intégration confirment la compatibilité
du prétraitement avec les transformations utilisées
par le script Machine Learning existant.

Les modèles déjà entraînés devront être réévalués
sur les données nettoyées.

## 9. Reproductibilité

Depuis la racine du projet, exécuter :

    uv run python src/preprocessing.py

## 10. Conclusion

Les données sont nettoyées, préparées et disponibles
pour les phases de Machine Learning et Deep Learning.

Le prétraitement est reproductible et réutilisable
pour les futures prédictions. 