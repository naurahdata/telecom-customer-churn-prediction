from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns



# Définition des chemins à partir de l'emplacement du script pour que celui-ci
# fonctionne quel que soit le répertoire depuis lequel il est lancé.
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)
OUTPUT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = OUTPUT_DIR / "reports" / "report_exploration" / "figures"
REPORT_PATH = OUTPUT_DIR / "exploration.txt"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le fichier CSV dans un tableau Pandas."""
    return pd.read_csv(path)


def save_churn_chart(data: pd.DataFrame) -> None:
    """Crée et enregistre le graphique du nombre de clients par statut de Churn."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=data, x="Churn", hue="Churn", palette={"Yes": "#e74c3c", "No": "#2ecc71"}, legend=False, ax=ax)
    ax.set_title("Répartition des clients selon le désabonnement")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Nombre de clients")
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_repartition_churn.png", dpi=150)
    plt.close(fig)


def save_numeric_charts(data: pd.DataFrame) -> None:
    """Compare les distributions numériques et l'ancienneté selon le Churn."""
    # Affiche les distributions des principales variables numériques par classe.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, column in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
        sns.histplot(data=data, x=column, hue="Churn", kde=True, bins=30, ax=ax)
        ax.set_title(f"Distribution de {column}")
    fig.suptitle("Distribution des variables numériques selon le désabonnement")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_distributions_numeriques.png", dpi=150)
    plt.close(fig)

    # Le diagramme en boîte permet de comparer l'ancienneté des deux groupes.
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=data, x="Churn", y="tenure", hue="Churn", legend=False, ax=ax)
    ax.set_title("Ancienneté selon le statut de désabonnement")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Ancienneté (mois)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_anciennete_churn.png", dpi=150)
    plt.close(fig)


def save_categorical_charts(data: pd.DataFrame) -> None:
    """Enregistre le nombre de clients avec ou sans Churn par catégorie."""
    for filename, column, title in [
        ("04_contract_churn.png", "Contract", "Désabonnement selon le type de contrat"),
        ("05_payment_churn.png", "PaymentMethod", "Désabonnement selon le moyen de paiement"),
        ("06_internet_churn.png", "InternetService", "Désabonnement selon le service Internet"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.countplot(data=data, x=column, hue="Churn", ax=ax)
        ax.set_title(title)
        ax.set_xlabel(column)
        ax.set_ylabel("Nombre de clients")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=150)
        plt.close(fig)


def save_correlation_chart(data: pd.DataFrame) -> None:
    """Calcule et visualise les corrélations entre variables numériques et Churn."""
    # Convertit la cible en indicateur numérique pour pouvoir calculer sa corrélation.
    numeric = data[["tenure", "MonthlyCharges", "TotalCharges"]].copy()
    numeric["ChurnYes"] = (data["Churn"] == "Yes").astype(int)
    correlation = numeric.corr(numeric_only=True)

    # La carte thermique affiche les coefficients de corrélation calculés.
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Corrélations entre les variables numériques")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_correlation.png", dpi=150)
    plt.close(fig)


def churn_rate_by(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Calcule le pourcentage de désabonnement pour chaque valeur d'une variable."""
    grouped = data.groupby(column, observed=True)["Churn"].apply(
        lambda values: (values == "Yes").mean() * 100
    )
    return grouped.sort_values(ascending=False).rename("Taux de Churn (%)").to_frame()


def explore(data: pd.DataFrame) -> str:
    """Analyse les données, produit les graphiques et rédige le rapport texte."""
    # Copie le jeu afin de convertir TotalCharges sans modifier le tableau d'origine.
    data = data.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Recense les valeurs manquantes, les doublons et la distribution de la cible.
    missing = data.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    duplicate_rows = int(data.duplicated().sum())
    duplicate_ids = (
        int(data["customerID"].duplicated().sum())
        if "customerID" in data.columns
        else 0
    )
    churn_counts = data["Churn"].value_counts(dropna=False)
    churn_percentages = data["Churn"].value_counts(normalize=True, dropna=False) * 100

    # Sépare les colonnes pour appliquer les statistiques adaptées à chaque type.
    numeric_columns = data.select_dtypes(include="number").columns
    categorical_columns = data.select_dtypes(exclude="number").columns

    # Assemble les constats et résultats dans les différentes sections du rapport.
    lines = [
        "EXPLORATION DES DONNÉES - TELCO CUSTOMER CHURN",
        "=" * 52,
        "",
        "1. CHARGEMENT ET COMPRÉHENSION DU JEU DE DONNÉES",
        "-" * 52,
        f"Source : {DATA_PATH}",
        f"Nombre de lignes (clients) : {data.shape[0]}",
        f"Nombre de colonnes (variables) : {data.shape[1]}",
        f"Dimensions finales : {data.shape}",
        "",
        "La variable cible est 'Churn'. Elle indique si un client a résilié son abonnement",
        "(Yes) ou si son contrat est toujours actif (No). Les autres colonnes décrivent",
        "l'identité, les services souscrits, le contrat, la facturation et l'ancienneté.",
        "",
        "2. DIMENSIONS ET TYPES DE VARIABLES",
        "-" * 52,
        "Types après conversion de TotalCharges en numérique :",
        data.dtypes.to_string(),
        "",
        f"Variables numériques : {len(numeric_columns)}",
        ", ".join(numeric_columns),
        f"Variables catégorielles ou textuelles : {len(categorical_columns)}",
        ", ".join(categorical_columns),
        "",
        "Remarque : TotalCharges était importée comme texte à cause de valeurs contenant",
        "des espaces. Elle est donc convertie en numérique avec une tolérance aux valeurs",
        "invalides, qui sont transformées en valeurs manquantes.",
        "",
        "3. VALEURS MANQUANTES ET DOUBLONS",
        "-" * 52,
        f"Nombre de doublons complets : {duplicate_rows}",
        f"Nombre d'identifiants customerID dupliqués : {duplicate_ids}",
        "",
        "Valeurs manquantes par colonne :",
        missing.to_string() if not missing.empty else "Aucune valeur manquante.",
        "",
        "Interprétation : les espaces présents dans TotalCharges deviennent 11 valeurs",
        "manquantes après conversion. Ces clients ont généralement une ancienneté de 0 mois",
        "et peuvent être traités comme nouveaux clients lors de la préparation des données.",
        "",
        "4. STATISTIQUES DESCRIPTIVES",
        "-" * 52,
        "Statistiques des variables numériques :",
        data[numeric_columns].describe().T.to_string(),
        "",
        "Statistiques des variables catégorielles :",
        data[categorical_columns].describe(include="all").T.to_string(),
        "",
        "5. RÉPARTITION DU DÉSABONNEMENT",
        "-" * 52,
        "Effectifs :",
        churn_counts.to_string(),
        "",
        "Pourcentages :",
        (churn_percentages.round(2).astype(str) + " %").to_string(),
        "",
        "Interprétation :",
        (
            f"La classe Churn=No représente {churn_percentages.get('No', 0):.2f} % des clients,"
            f" contre {churn_percentages.get('Yes', 0):.2f} % pour Churn=Yes."
        ),
        "Le jeu de données est déséquilibré : il contient nettement plus de clients restants",
        "que de clients ayant résilié. Cette asymétrie devra être prise en compte lors",
        "du choix des métriques et de l'entraînement des modèles.",
        "",
        "6. ANALYSE CROISÉE ET INTERPRÉTATION",
        "-" * 52,
    ]

    for column in ["Contract", "PaymentMethod", "InternetService"]:
        lines.append(f"\nTaux de désabonnement selon {column} :")
        lines.append(churn_rate_by(data, column).round(2).to_string())

    # Ajoute au rapport les noms des graphiques et une interprétation générale.
    lines.extend(
        [
            "",
            "7. GRAPHES PRODUITS",
            "-" * 52,
            "Les graphiques suivants ont été enregistrés dans exploration des données/reports/report_exploration/figures :",
            "- 01_repartition_churn.png : répartition globale du désabonnement.",
            "- 02_distributions_numeriques.png : distributions de tenure, MonthlyCharges et TotalCharges.",
            "- 03_anciennete_churn.png : comparaison de l'ancienneté entre les deux classes.",
            "- 04_contract_churn.png : désabonnement selon le type de contrat.",
            "- 05_payment_churn.png : désabonnement selon le moyen de paiement.",
            "- 06_internet_churn.png : désabonnement selon le service Internet.",
            "- 07_correlation.png : matrice de corrélation des variables numériques.",
            "",
            "8. INTERPRÉTATION GÉNÉRALE",
            "-" * 52,
            "- Le désabonnement est moins élevé chez les clients ayant un contrat à plus longue durée.",
            "- Les clients récemment arrivés présentent souvent un risque de départ plus élevé.",
            "- Les charges mensuelles élevées semblent associées à une plus forte probabilité de départ.",
            "- Les méthodes de paiement et le type de service Internet sont aussi liés à des taux",
            "  de désabonnement différents.",
            "- Les corrélations seules ne permettent pas d'établir une causalité : elles servent",
            "  à identifier des pistes à confirmer avec des modèles prédictifs.",
            "",
            "CONCLUSION",
            "-" * 52,
            "Le jeu contient 7043 clients et 21 variables. Le désabonnement concerne environ",
            "26,54 % des clients. Les principales variables à surveiller pour la modélisation",
            "sont l'ancienneté, les charges mensuelles, le type de contrat, le moyen de paiement",
            "et les services Internet souscrits.",
        ]
    )

    report = "\n".join(
        line.rstrip() for line in "\n".join(lines).split("\n")
    ) + "\n"

    # Crée le dossier de sortie si nécessaire, puis génère et enregistre les résultats.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    save_churn_chart(data)
    save_numeric_charts(data)
    save_categorical_charts(data)
    save_correlation_chart(data)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nRapport enregistré dans : {REPORT_PATH}")
    print(f"Graphiques enregistrés dans : {FIGURES_DIR}")
    return report


# Lance l'analyse uniquement lorsque ce fichier est exécuté directement.
if __name__ == "__main__":
    explore(load_data())
