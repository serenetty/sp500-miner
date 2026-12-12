import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sp500miner.data import INDEX
from sp500miner.metrics import annual_return, annual_volatility
from sp500miner.ui import CONTEXT, DOWN, NAVY, caption, chart, get_data, hero, note, pct

data = get_data()
feat = data["features"].reset_index().rename(columns={"index": "symbol"})
r_idx = data["returns"][INDEX]

hero("Risque et rendement", "Le risque est-il récompensé ?",
     "Chaque point est une action, placée selon sa volatilité (risque) et son rendement annualisé sur la "
     "période. La théorie financière dit qu'un investisseur exige d'être payé pour prendre du risque : "
     "vérifions-le sur les données.")

sectors = sorted(feat["secteur"].unique())
highlight = st.selectbox("Mettre en évidence un secteur", ["Aucun"] + sectors, index=1 + sectors.index("Technologie"))
feat["groupe"] = np.where(feat["secteur"] == highlight, highlight, "autres actions")

base = alt.Chart(feat).encode(
    x=alt.X("volatilité:Q", title="volatilité annualisée (risque)", axis=alt.Axis(format="%")),
    y=alt.Y("rendement annuel:Q", title="rendement annualisé", axis=alt.Axis(format="%")),
    tooltip=["symbol", "name", "secteur", alt.Tooltip("rendement annuel:Q", format=".1%"),
             alt.Tooltip("volatilité:Q", format=".1%"), alt.Tooltip("sharpe:Q", format=".2f"),
             alt.Tooltip("beta:Q", format=".2f")])
others = base.transform_filter(alt.datum.groupe == "autres actions").mark_circle(size=34, color=CONTEXT, opacity=0.7)
focus = base.transform_filter(alt.datum.groupe != "autres actions").mark_circle(
    size=55, color=NAVY, opacity=0.9, stroke="white", strokeWidth=0.6)
index_pt = pd.DataFrame({"volatilité": [annual_volatility(r_idx)], "rendement annuel": [annual_return(r_idx)],
                         "label": ["S&P 500"]})
idx_mark = alt.Chart(index_pt).mark_point(shape="diamond", size=180, filled=True, color=DOWN,
                                          stroke="white", strokeWidth=1).encode(
    x="volatilité:Q", y="rendement annuel:Q", tooltip=["label"])
idx_text = alt.Chart(index_pt).mark_text(dx=10, align="left", fontWeight=600, color=DOWN).encode(
    x="volatilité:Q", y="rendement annuel:Q", text="label")
zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#B9B5AD", strokeDash=[3, 3]).encode(y="y:Q")
chart((zero + others + focus + idx_mark + idx_text).interactive(), height=470)
caption("Survolez un point pour voir l'entreprise ; molette pour zoomer. Losange rouge : l'indice lui-même.")

corr = feat["volatilité"].corr(feat["rendement annuel"])
best_sharpe = feat.nlargest(1, "sharpe").iloc[0]
note(f"<p>Sur ces cinq ans, la relation risque/rendement est <b>faible</b> (corrélation {corr:+.2f}) : "
     f"beaucoup d'actions très volatiles ont perdu de l'argent. La théorie parle de rendement <i>espéré</i> ; "
     f"sur une seule période, la chance et les événements propres à chaque entreprise dominent.</p>"
     f"<p>L'indice (losange) se situe très à gauche : il offre un rendement proche de l'action moyenne avec "
     f"une volatilité bien plus faible. C'est l'argument principal pour la diversification.</p>"
     f"<p>Le <b>ratio de Sharpe</b> = rendement / volatilité mesure le rendement obtenu par unité de risque. "
     f"Le meilleur de la période : {best_sharpe['name']} ({best_sharpe['sharpe']:.2f}).</p>")

# --------------------------------------------------------------------------- #
st.header("Comparer les secteurs", anchor=False)
metric = st.segmented_control("Indicateur", ["volatilité", "rendement annuel", "beta", "drawdown max", "sharpe"],
                              default="volatilité") or "volatilité"
fmt = ".2f" if metric in ("beta", "sharpe") else "%"
order = feat.groupby("secteur")[metric].median().sort_values(ascending=metric == "drawdown max").index.tolist()
box = alt.Chart(feat).mark_boxplot(size=16, color=NAVY, median={"color": "white"},
                                   outliers={"size": 12, "color": CONTEXT}, ticks=False, rule={"color": "#8C877D"}).encode(
    x=alt.X(f"{metric}:Q", title=metric, axis=alt.Axis(format=fmt)),
    y=alt.Y("secteur:N", sort=order, title=None))
chart(box, height=380)
note("<p>Une <b>boîte à moustaches</b> résume une distribution : la barre blanche est la médiane, la boîte "
     "contient la moitié centrale des actions (du 1<sup>er</sup> au 3<sup>e</sup> quartile), les moustaches "
     "s'étendent jusqu'à 1,5 fois la hauteur de la boîte, et les points isolés sont les valeurs extrêmes.</p>"
     "<p>Les secteurs <b>défensifs</b> (services publics, consommation de base, santé) ont une faible "
     "volatilité et un bêta inférieur à 1 : on consomme de l'électricité et du dentifrice même en récession. "
     "La <b>technologie</b> amplifie les mouvements du marché (bêta médian ≈ 1,4). Cas intéressant : "
     "l'<b>énergie</b> est volatile mais a un bêta faible, car elle suit surtout le prix du pétrole, qui "
     "n'évolue pas comme le reste de la bourse. Risque élevé ne veut donc pas dire bêta élevé : "
     "le bêta ne mesure que le risque lié au marché.</p>", title="Lire le graphique")

# --------------------------------------------------------------------------- #
st.header("Les extrêmes", anchor=False)
cols = ["symbol", "name", "secteur", "rendement annuel", "volatilité", "sharpe", "drawdown max"]
config = {"rendement annuel": st.column_config.NumberColumn(format="percent"),
          "volatilité": st.column_config.NumberColumn(format="percent"),
          "drawdown max": st.column_config.NumberColumn(format="percent"),
          "sharpe": st.column_config.NumberColumn(format="%.2f"),
          "name": "entreprise"}
left, right = st.columns(2)
left.markdown("**Meilleurs rendements**")
left.dataframe(feat.nlargest(10, "rendement annuel")[cols], hide_index=True, column_config=config, width="stretch")
right.markdown("**Pires rendements**")
right.dataframe(feat.nsmallest(10, "rendement annuel")[cols], hide_index=True, column_config=config, width="stretch")
