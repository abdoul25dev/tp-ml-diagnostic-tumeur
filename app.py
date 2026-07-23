"""
Application Streamlit - Prediction du diagnostic (Wisconsin Breast Cancer)
Projet Machine Learning - Session Normale M1 Data Science
Etudiant : Abdoul Ganiou Telly
Dataset : wisc_bc_data | Cible : diagnosis | Algorithme : Random Forest
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

# ----------------------------------------------------------------------
# Configuration generale de la page
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Diagnostic tumeur - Random Forest",
    layout="wide",
)

PRIMARY = "#1F5F5B"
SECONDARY = "#D97D54"

sns.set_style("whitegrid")


# ----------------------------------------------------------------------
# Chargement des ressources (modele, scaler, donnees, metriques)
# Mis en cache pour eviter de recharger a chaque interaction
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(os.path.join(BASE_DIR, "models", "random_forest_final.pkl"))


@st.cache_resource
def load_scaler():
    return joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))


@st.cache_data
def load_feature_names():
    return joblib.load(os.path.join(BASE_DIR, "models", "feature_names.pkl"))


@st.cache_data
def load_feature_stats():
    return pd.read_csv(os.path.join(BASE_DIR, "models", "feature_stats.csv"), index_col=0)


@st.cache_data
def load_raw_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "wisc_bc_data.csv")).drop(columns=["id"])
    return df


@st.cache_data
def load_metrics():
    return joblib.load(os.path.join(BASE_DIR, "models", "metrics_summary.pkl"))


@st.cache_data
def load_feature_importances():
    return joblib.load(os.path.join(BASE_DIR, "models", "feature_importances.pkl"))


@st.cache_data
def load_confusion_matrix():
    return joblib.load(os.path.join(BASE_DIR, "models", "confusion_matrix.pkl"))


@st.cache_data
def load_roc_data():
    return joblib.load(os.path.join(BASE_DIR, "models", "roc_data.pkl"))


model = load_model()
feature_names = load_feature_names()
feature_stats = load_feature_stats()
raw_data = load_raw_data()
metrics = load_metrics()

FEATURE_GROUPS = {
    "Mean (valeur moyenne)": [c for c in feature_names if c.endswith("_mean")],
    "SE (erreur standard)": [c for c in feature_names if c.endswith("_se")],
    "Worst (valeurs extremes)": [c for c in feature_names if c.endswith("_worst")],
}


# ----------------------------------------------------------------------
# Navigation laterale
# ----------------------------------------------------------------------
st.sidebar.title("Diagnostic tumeur mammaire")
st.sidebar.caption("Wisconsin Breast Cancer - Random Forest")
page = st.sidebar.radio(
    "Navigation",
    ["Prediction", "Exploration des donnees", "Performance du modele"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Projet ML - Session normale M1 DS**\n\n"
    "Etudiant : Abdoul Ganiou Telly\n\n"
    "Dataset : wisc_bc_data | Algorithme : Random Forest"
)


# ----------------------------------------------------------------------
# Page 1 - Prediction
# ----------------------------------------------------------------------
def page_prediction():
    st.title("Prediction du diagnostic")
    st.write(
        "Renseignez les caracteristiques mesurees sur le noyau cellulaire pour obtenir "
        "une prediction du diagnostic (Benin ou Malin) a partir du modele Random Forest "
        "final entraine sur le jeu de donnees Wisconsin Breast Cancer."
    )

    st.markdown("### Mode de saisie")
    input_mode = st.radio(
        "Choisissez comment renseigner les valeurs",
        ["Utiliser un patient existant (echantillon)", "Saisie manuelle des variables"],
        horizontal=True,
    )

    input_values = {}

    if input_mode == "Utiliser un patient existant (echantillon)":
        sample_idx = st.slider(
            "Choisir un index d'observation dans le jeu de donnees", 0, len(raw_data) - 1, 0
        )
        sample_row = raw_data.iloc[sample_idx]
        st.write("Diagnostic reel de cette observation :", "**" + sample_row["diagnosis"] + "**")
        for col in feature_names:
            input_values[col] = float(sample_row[col])
        with st.expander("Voir / modifier les valeurs de cette observation"):
            for group_name, cols in FEATURE_GROUPS.items():
                st.markdown(f"**{group_name}**")
                n_cols = 3
                grid = st.columns(n_cols)
                for i, col in enumerate(cols):
                    row = feature_stats.loc[col]
                    with grid[i % n_cols]:
                        input_values[col] = st.number_input(
                            col,
                            min_value=float(row["min"]),
                            max_value=float(row["max"]),
                            value=float(input_values[col]),
                            key=f"num_{col}",
                        )
    else:
        for group_name, cols in FEATURE_GROUPS.items():
            st.markdown(f"**{group_name}**")
            n_cols = 3
            grid = st.columns(n_cols)
            for i, col in enumerate(cols):
                row = feature_stats.loc[col]
                with grid[i % n_cols]:
                    input_values[col] = st.slider(
                        col,
                        min_value=float(row["min"]),
                        max_value=float(row["max"]),
                        value=float(row["50%"]),
                        key=f"slider_{col}",
                    )

    st.markdown("---")

    if st.button("Lancer la prediction", type="primary"):
        X_input = pd.DataFrame([[input_values[c] for c in feature_names]], columns=feature_names)
        prediction = model.predict(X_input)[0]
        probability = model.predict_proba(X_input)[0]

        col1, col2 = st.columns([1, 1])

        with col1:
            if prediction == 1:
                st.error("Prediction : Tumeur MALIGNE (M)")
            else:
                st.success("Prediction : Tumeur BENIGNE (B)")
            st.metric("Probabilite - Malin", f"{probability[1] * 100:.1f} %")
            st.metric("Probabilite - Benin", f"{probability[0] * 100:.1f} %")

        with col2:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.barh(["Benin", "Malin"], [probability[0], probability[1]], color=[PRIMARY, SECONDARY])
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probabilite")
            for i, v in enumerate([probability[0], probability[1]]):
                ax.text(v + 0.02, i, f"{v * 100:.1f} %", va="center", fontweight="bold")
            st.pyplot(fig)

        st.info(
            "Ce resultat est produit par un modele statistique entraine sur des donnees "
            "historiques ; il ne remplace en aucun cas un diagnostic medical professionnel."
        )


# ----------------------------------------------------------------------
# Page 2 - Exploration des donnees
# ----------------------------------------------------------------------
def page_exploration():
    st.title("Exploration des donnees")
    st.write(
        "Cette page presente le jeu de donnees Wisconsin Breast Cancer utilise pour "
        "entrainer le modele : 569 observations et 30 variables explicatives, decrivant "
        "les caracteristiques de noyaux cellulaires."
    )

    st.markdown("### Apercu du jeu de donnees")
    st.dataframe(raw_data.head(10))

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Repartition de la variable cible")
        counts = raw_data["diagnosis"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(counts.index, counts.values, color=[PRIMARY, SECONDARY])
        ax.set_ylabel("Nombre d'observations")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha="center", fontweight="bold")
        st.pyplot(fig)
        st.caption(
            f"Benin (B) : {counts['B']} observations ({counts['B'] / len(raw_data) * 100:.1f} %) | "
            f"Malin (M) : {counts['M']} observations ({counts['M'] / len(raw_data) * 100:.1f} %)"
        )

    with col2:
        st.markdown("### Statistiques descriptives")
        selected_var = st.selectbox("Choisir une variable", feature_names, index=0)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.boxplot(
            data=raw_data, x="diagnosis", y=selected_var, hue="diagnosis",
            palette={"B": PRIMARY, "M": SECONDARY}, legend=False, ax=ax,
        )
        ax.set_title(f"{selected_var} selon le diagnostic")
        st.pyplot(fig)

    st.markdown("### Matrice de correlation des variables")
    with st.expander("Afficher la matrice de correlation complete"):
        fig, ax = plt.subplots(figsize=(14, 12))
        corr = raw_data.drop(columns=["diagnosis"]).corr()
        sns.heatmap(corr, cmap="RdBu_r", center=0, square=True, linewidths=0.2, ax=ax)
        st.pyplot(fig)
        st.caption(
            "Les groupes de variables mean / se / worst partagent une forte correlation "
            "interne, notamment entre radius, perimeter et area."
        )


# ----------------------------------------------------------------------
# Page 3 - Performance du modele
# ----------------------------------------------------------------------
def page_performance():
    st.title("Performance du modele")
    st.write(
        "Le modele final est un Random Forest dont les hyperparametres ont ete "
        "optimises par recherche aleatoire avec validation croisee, apres comparaison "
        "d'une version sous-apprenante (underfit) et d'une version sur-apprenante (overfit)."
    )

    st.markdown("### Metriques sur le jeu de test")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f} %")
    col2.metric("Precision", f"{metrics['precision'] * 100:.1f} %")
    col3.metric("Rappel", f"{metrics['recall'] * 100:.1f} %")
    col4.metric("F1-score", f"{metrics['f1_score'] * 100:.1f} %")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.caption(
        f"F1-score moyen en validation croisee (5 plis) : "
        f"{metrics['cv_f1_mean']:.3f} (+/- {metrics['cv_f1_std']:.3f})"
    )

    st.markdown("### Meilleurs hyperparametres retenus")
    st.json(metrics["best_params"])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Matrice de confusion")
        cm = load_confusion_matrix()
        fig, ax = plt.subplots(figsize=(5, 4.5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benin", "Malin"])
        disp.plot(ax=ax, cmap="Greens", colorbar=False)
        st.pyplot(fig)

    with col2:
        st.markdown("### Courbe ROC")
        roc_data = load_roc_data()
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot(roc_data["fpr"], roc_data["tpr"], color=PRIMARY, linewidth=2.5,
                label=f"ROC (AUC = {roc_data['auc']:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hasard")
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.legend()
        st.pyplot(fig)

    st.markdown("### Importance des variables")
    importances = load_feature_importances()
    top_n = st.slider("Nombre de variables a afficher", 5, 30, 15)
    fig, ax = plt.subplots(figsize=(9, top_n * 0.35 + 1))
    importances.head(top_n).iloc[::-1].plot(kind="barh", color=PRIMARY, ax=ax)
    ax.set_xlabel("Importance (Gini)")
    st.pyplot(fig)

    st.markdown("### Comparaison underfit / overfit / modele final")
    st.image(os.path.join(BASE_DIR, "models", "fig_underfit_vs_overfit.png"), width='stretch')
    st.image(os.path.join(BASE_DIR, "models", "fig_learning_curves.png"), width='stretch')
    st.caption(
        "Le modele underfit (1 arbre, profondeur 1) sous-apprend : ses scores train et test "
        "sont tous deux faibles. Le modele overfit (arbres non contraints) sur-apprend : score "
        "train quasi parfait mais ecart net avec le test. Le modele final, issu d'une recherche "
        "d'hyperparametres a partir de cette comparaison, offre le meilleur compromis biais-variance."
    )


# ----------------------------------------------------------------------
# Routage
# ----------------------------------------------------------------------
if page == "Prediction":
    page_prediction()
elif page == "Exploration des donnees":
    page_exploration()
elif page == "Performance du modele":
    page_performance()
