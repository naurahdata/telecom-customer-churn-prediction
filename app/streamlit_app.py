"""
APPLICATION STREAMLIT
Responsable : Yann Openda Mielo

Fonctionnalités :
- Présenter le projet.
- Charger les modèles entraînés.
- Permettre la saisie des informations client.
- Prédire le risque de désabonnement.
- Afficher les résultats.
"""

import streamlit as st


def main():
    st.title("Prédiction du désabonnement des clients télécoms")
    st.write("Bienvenue dans notre application de prédiction du churn.")


if __name__ == "__main__":
    main()