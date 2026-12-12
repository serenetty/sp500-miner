import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sp500miner.data import INDEX, quality_report
from sp500miner.metrics import annual_return, annual_volatility, drawdown
from sp500miner.ui import DOWN, NAVY, UP, caption, chart, get_data, hero, note, pct

data = get_data()
idx = data["prices"][INDEX].dropna()
feat = data["features"]
r_idx = np.log(idx / idx.shift(1)).dropna()

hero("S&P 500 · analyse exploratoire",
     "Cinq ans de marché américain",
     "Le S&P 500 regroupe les ~500 plus grandes entreprises cotées aux États-Unis, soit environ 80 % "
     "de la capitalisation boursière du pays. Son niveau est une moyenne des cours <b>pondérée par la "
     "taille</b> des entreprises : Apple ou Microsoft y pèsent bien plus qu'une petite entreprise "
     "industrielle. Cette page donne la vue d'ensemble ; les suivantes descendent au niveau des actions, "
     "puis appliquent des algorithmes de fouille de données.")

dd = drawdown(idx)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Période", f"{idx.index[0]:%m/%Y} – {idx.index[-1]:%m/%Y}", help="Jours de bourse uniquement.")
c2.metric("Actions analysées", f"{len(feat)} / {len(data['constituents'])}",
          help="Après contrôle qualité (voir plus bas).")
c3.metric("Rendement annualisé", pct(annual_return(r_idx), signed=True))
c4.metric("Volatilité annualisée", pct(annual_volatility(r_idx)))
c5.metric("Pire baisse", pct(dd.min()), help=f"Atteinte le {dd.idxmin():%d/%m/%Y}.")

# --------------------------------------------------------------------------- #
st.header("L'indice et ses baisses", anchor=False)
frame = pd.DataFrame({"date": idx.index, "niveau": idx.values, "baisse": dd.values})
base = alt.Chart(frame).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y")))
level = base.mark_line(color=NAVY).encode(
    y=alt.Y("niveau:Q", title="niveau de l'indice", scale=alt.Scale(zero=False)),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("niveau:Q", format=",.0f")])
under = base.mark_area(color=DOWN, opacity=0.25, line={"color": DOWN, "strokeWidth": 1}).encode(
    y=alt.Y("baisse:Q", title="baisse depuis le sommet", axis=alt.Axis(format="%")),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("baisse:Q", format=".1%")])
chart(alt.vconcat(level.properties(height=260), under.properties(height=110)).resolve_scale(x="shared"))
note(f"<p>Le graphique du bas est le <b>drawdown</b> : l'écart entre le niveau du jour et le plus haut "
     f"atteint jusque-là. Il mesure la douleur réellement vécue par un investisseur. Le pire moment de la "
     f"période est le {dd.idxmin():%d/%m/%Y} ({pct(dd.min())}), au cœur du marché baissier de 2022 "
     f"(inflation et hausse rapide des taux d'intérêt).</p>"
     f"<p>Sur la période, l'indice rapporte {pct(annual_return(r_idx))} par an pour une volatilité de "
     f"{pct(annual_volatility(r_idx))}. L'action médiane est presque deux fois plus volatile "
     f"({pct(feat['volatilité'].median())}) : c'est l'effet de la <b>diversification</b>, les baisses des "
     f"unes compensant en partie les hausses des autres.</p>")

# --------------------------------------------------------------------------- #
st.header("Les secteurs", anchor=False)
st.markdown("Chaque entreprise appartient à l'un des 11 secteurs de la classification **GICS** "
            "(Global Industry Classification Standard). Ce secteur sera notre *vérité terrain* : les "
            "algorithmes de clustering ne le voient jamais, mais on vérifiera s'ils le retrouvent.")

sect = feat.groupby("secteur").agg(
    actions=("name", "size"), rendement=("rendement annuel", "median"), volatilite=("volatilité", "median"))
sect = sect.reset_index().sort_values("rendement", ascending=False)
left, right = st.columns([1.35, 1])
with left:
    bars = alt.Chart(sect).mark_bar(height=16).encode(
        x=alt.X("rendement:Q", title="rendement annualisé médian des actions du secteur", axis=alt.Axis(format="%")),
        y=alt.Y("secteur:N", sort="-x", title=None),
        color=alt.condition("datum.rendement >= 0", alt.value(UP), alt.value(DOWN)),
        tooltip=["secteur", alt.Tooltip("rendement:Q", format=".1%"), alt.Tooltip("volatilite:Q", format=".1%",
                                                                                  title="volatilité médiane"),
                 "actions"])
    labels = bars.mark_text(align="left", dx=4, fontSize=11, color="#45423C").encode(
        text=alt.Text("rendement:Q", format="+.1%"), color=alt.value("#45423C"))
    chart((bars + labels).properties(title="Performance par secteur"), height=360)
with right:
    count = alt.Chart(sect).mark_bar(height=16, color=NAVY).encode(
        x=alt.X("actions:Q", title="nombre d'actions"), y=alt.Y("secteur:N", sort="-x", title=None),
        tooltip=["secteur", "actions"])
    chart((count + count.mark_text(align="left", dx=4, fontSize=11, color="#45423C").encode(text="actions:Q"))
          .properties(title="Taille des secteurs"), height=360)
caption("On utilise la médiane plutôt que la moyenne : quelques actions extrêmes (+70 % par an) "
        "tireraient la moyenne vers le haut.")

# --------------------------------------------------------------------------- #
st.header("Qualité des données", anchor=False)
q = quality_report(data["prices"])
excluded = q.loc[sorted(set(q.index) - set(data["clean"].columns) - {INDEX})]
excluded = excluded.join(data["constituents"][["name", "secteur"]])
excluded["raison"] = np.where(excluded["manquants"] > 0.95, "série vide (données cassées)",
                              "entrée en bourse ou scission récente")
st.markdown(f"Avant toute analyse, on vérifie les données. Sur {len(q) - 1} actions, **{len(excluded)} sont "
            f"exclues** des analyses multi-actions car il leur manque plus de 5 % de l'historique :")
st.dataframe(
    excluded[["name", "secteur", "premier jour", "manquants", "raison"]].rename(columns={"name": "entreprise"}),
    width="stretch",
    column_config={"manquants": st.column_config.ProgressColumn("données manquantes", format="percentage",
                                                                min_value=0, max_value=1)})
note("<p><b>Valeurs aberrantes : on vérifie avant de supprimer.</b> Certaines actions ont des variations "
     "journalières extrêmes (Globe Life −53 % en avril 2024 après le rapport d'un vendeur à découvert, "
     "Carvana +56 % en 2023, Moderna +177 % en août 2026). Une erreur de données revient en général à la "
     "normale le lendemain ; ici le cours reste au nouveau niveau, ce sont donc de vrais événements. "
     "Les supprimer effacerait justement les jours les plus informatifs.</p>"
     "<p><b>Biais du survivant.</b> On analyse les entreprises qui sont dans l'indice <i>aujourd'hui</i>. "
     "Celles qui en sont sorties après de mauvaises performances manquent : les rendements observés sont "
     "donc un peu trop optimistes.</p>", title="Deux pièges classiques")
