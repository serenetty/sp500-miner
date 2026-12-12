import streamlit as st

from sp500miner.ui import get_data, hero, note

data = get_data()
start, end = data["clean"].index[0], data["clean"].index[-1]

hero("Projet", "Méthodologie",
     "Le chemin complet des données brutes aux résultats, les choix effectués et leurs limites.")

st.header("Le pipeline", anchor=False)
st.markdown(f"""
| Étape | Ce qu'on fait | Pourquoi |
|---|---|---|
| **1. Collecte** | Composition de l'indice (Wikipedia, secteurs GICS) et cours quotidiens ajustés sur 5 ans (Yahoo Finance, `data/download_data.py`) | Données publiques, reproductibles ; stockées dans le dépôt pour travailler hors ligne |
| **2. Contrôle qualité** | Valeurs manquantes par action, trous internes, variations extrêmes | Repérer les données cassées et les entreprises récemment cotées |
| **3. Nettoyage** | Exclusion des séries avec > 5 % de manquants ; petits trous (≤ 5 jours) comblés par la dernière valeur ; panel commun du {start:%d/%m/%Y} au {end:%d/%m/%Y} | Les analyses multi-actions exigent la même fenêtre pour toutes les actions |
| **4. Transformation** | Rendements logarithmiques ; version « sans effet marché » (résidus de régression sur l'indice) | Comparer des actions de prix différents ; isoler ce qui est propre à chaque action |
| **5. Indicateurs** | Rendement et volatilité annualisés, Sharpe, bêta, drawdown max, asymétrie, kurtosis | Résumer chaque action pour l'EDA et le clustering de profils |
| **6. Clustering** | K-Medoids (implémentation maison) et CAH sur distance de corrélation ; K-Means sur profils | Retrouver la structure du marché sans étiquettes |
| **7. Règles d'association** | Jours → paniers de mouvements sectoriels ; Apriori et FP-Growth (mlxtend) | Découvrir contagions et rotations entre secteurs |
| **8. Évaluation** | Silhouette (interne) ; ARI, NMI, pureté vs secteurs GICS (externe) ; support, confiance, lift | Juger les résultats objectivement |
""")

st.header("Limites", anchor=False)
note("<p><b>Biais du survivant</b> : on étudie la composition actuelle de l'indice ; les entreprises sorties "
     "après de mauvaises performances manquent, ce qui embellit les rendements passés.</p>"
     "<p><b>Une seule période</b> : 5 ans incluant le marché baissier de 2022. Les corrélations et les "
     "rendements changent selon les régimes de marché (voir la corrélation glissante).</p>"
     "<p><b>Simplifications</b> : ratio de Sharpe sans taux sans risque ; secteurs pondérés de façon égale "
     "(l'indice, lui, pondère par la capitalisation).</p>"
     "<p><b>Pas de prédiction</b> : ce projet décrit le passé. Une règle d'association n'est pas une stratégie "
     "de trading : elle décrit des mouvements <i>simultanés</i>, connus seulement à la clôture.</p>",
     title="Ce qu'il faut garder en tête")

st.header("Reproduire", anchor=False)
st.code("""python data/download_data.py          # télécharger des données fraîches (optionnel)
streamlit run app.py                  # lancer l'application
python experiments/run_experiments.py # régénérer les résultats chiffrés et les figures
pytest                                # tests""", language="bash")
