# Application Streamlit - Diagnostic tumeur (Wisconsin Breast Cancer)

Projet Machine Learning - Session Normale M1 Data Science
Etudiant : Abdoul Ganiou Telly
Dataset : wisc_bc_data | Cible : diagnosis | Algorithme : Random Forest

## Contenu du dossier

```
app/
  app.py                 application Streamlit (3 pages : Prediction, Exploration, Performance)
  requirements.txt       dependances Python
  data/
    wisc_bc_data.csv     jeu de donnees source
  models/
    random_forest_final.pkl   modele final entraine (Notebook 2)
    scaler.pkl                 standardiseur (Notebook 1)
    feature_names.pkl          liste ordonnee des 30 variables
    feature_stats.csv          min / max / moyenne / mediane par variable (bornes des sliders)
    metrics_summary.pkl        metriques du modele final
    feature_importances.pkl    importance des variables
    confusion_matrix.pkl       matrice de confusion (test)
    roc_data.pkl                donnees de la courbe ROC (test)
    fig_underfit_vs_overfit.png
    fig_learning_curves.png
```

## Test en local

Depuis le dossier `app/` :

```
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur (http://localhost:8501).

## Deploiement sur Streamlit Community Cloud (gratuit)

1. Creer un depot GitHub (public ou prive) et y pousser exactement le contenu de ce dossier
   `app/` (app.py, requirements.txt, data/, models/) a la racine du depot, ou dans un
   sous-dossier (dans ce cas, indiquer le chemin complet du fichier principal a l'etape 4).

   ```
   git init
   git add .
   git commit -m "Application Streamlit - diagnostic tumeur"
   git branch -M main
   git remote add origin <URL_DU_DEPOT_GITHUB>
   git push -u origin main
   ```

2. Aller sur https://share.streamlit.io et se connecter avec un compte GitHub.

3. Cliquer sur "New app" (Creer une application).

4. Choisir le depot GitHub, la branche `main`, et indiquer `app.py` comme fichier principal
   (ou `app/app.py` si le dossier `app/` n'est pas a la racine du depot).

5. Cliquer sur "Deploy". Le premier deploiement prend une a deux minutes (installation des
   dependances listees dans `requirements.txt`).

6. Une fois deploye, Streamlit Cloud fournit une URL publique du type :
   `https://<nom-app>-<identifiant>.streamlit.app`

   C'est ce lien qui doit etre envoye au professeur avec les 2 notebooks.

## Points de verification avant envoi

- L'application demarre sans erreur et les 3 pages (Prediction, Exploration des donnees,
  Performance du modele) s'affichent correctement.
- Le dossier `models/` contient bien tous les fichiers `.pkl` et `.png` cites ci-dessus
  (ils sont necessaires au fonctionnement de l'app, l'app ne re-entraine jamais le modele).
- Le fichier `data/wisc_bc_data.csv` est present (utilise pour la page Exploration et le mode
  "patient existant" de la page Prediction).
