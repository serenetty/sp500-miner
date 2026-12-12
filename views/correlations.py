import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sp500miner.data import INDEX
from sp500miner.ui import NAVY, SEQ_BLUE, caption, chart, get_data, hero, note

data = get_data()
feat = data["features"]
cons = data["constituents"]

hero("Corrélations", "Qui bouge avec qui ?",
     "La corrélation ρ entre deux actions mesure à quel point leurs rendements quotidiens évoluent ensemble : "
     "+1 = toujours dans le même sens, 0 = aucun lien, −1 = toujours en sens opposé. C'est la matière première "
     "du clustering de la page suivante.")

mode = st.segmented_control("Rendements utilisés", ["bruts", "sans effet marché"], default="bruts") or "bruts"
R = data["returns"].drop(columns=INDEX) if mode == "bruts" else data["neutral"]


@st.cache_data
def sector_corr(neutral: bool) -> tuple[pd.DataFrame, float]:
    R = get_data()["neutral"] if neutral else get_data()["returns"].drop(columns=INDEX)
    C = R.corr()
    sec = get_data()["features"].loc[C.index, "secteur"]
    names = sorted(sec.unique())
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        ia = (sec == a).to_numpy()
        for b in names:
            ib = (sec == b).to_numpy()
            block = C.to_numpy()[np.ix_(ia, ib)]
            out.loc[a, b] = block[~np.eye(*block.shape, dtype=bool)].mean() if a == b else block.mean()
    avg = C.to_numpy()[np.triu_indices(len(C), 1)].mean()
    return out, float(avg)


@st.cache_data
def top_pairs(neutral: bool, n: int = 15) -> pd.DataFrame:
    R = get_data()["neutral"] if neutral else get_data()["returns"].drop(columns=INDEX)
    C = R.corr().to_numpy()
    iu = np.triu_indices(len(C), 1)
    order = np.argsort(C[iu])[::-1][:n]
    syms = R.columns
    f = get_data()["features"]
    return pd.DataFrame({
        "action 1": [f"{syms[iu[0][i]]} — {f.loc[syms[iu[0][i]], 'name']}" for i in order],
        "action 2": [f"{syms[iu[1][i]]} — {f.loc[syms[iu[1][i]], 'name']}" for i in order],
        "même secteur": [f.loc[syms[iu[0][i]], "secteur"] == f.loc[syms[iu[1][i]], "secteur"] for i in order],
        "corrélation": C[iu][order],
    })


M, avg = sector_corr(mode != "bruts")
long = M.reset_index(names="secteur A").melt("secteur A", var_name="secteur B", value_name="corrélation")
order = M.index.tolist()
heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=1.5).encode(
    x=alt.X("secteur B:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40)),
    y=alt.Y("secteur A:N", sort=order, title=None),
    color=alt.Color("corrélation:Q", scale=alt.Scale(range=SEQ_BLUE, zero=False), legend=alt.Legend(orient="right")),
    tooltip=["secteur A", "secteur B", alt.Tooltip("corrélation:Q", format=".2f")])
text = heat.mark_text(fontSize=10).encode(
    text=alt.Text("corrélation:Q", format=".2f"), color=alt.value("#1B1B1F"))
chart((heat + text).properties(title="Corrélation moyenne entre les actions de deux secteurs"), height=470)
diag = np.diag(M.to_numpy()).mean()
off = M.to_numpy()[~np.eye(len(M), dtype=bool)].mean()
note(f"<p>Corrélation moyenne entre deux actions quelconques : <b>{avg:.2f}</b>. Entre deux actions du "
     f"<b>même</b> secteur (diagonale) : <b>{diag:.2f}</b> en moyenne, contre <b>{off:.2f}</b> entre secteurs "
     f"différents. Les secteurs forment donc des blocs de co-mouvement, et c'est ce que le clustering exploite.</p>"
     + ("<p>En rendements bruts, toutes les cases sont positives : un facteur commun, le <b>marché</b>, fait "
        "monter et baisser tout le monde ensemble. Passez en « sans effet marché » : on retire à chaque action "
        "la part de son mouvement expliquée par l'indice (régression r = α + β·r<sub>marché</sub> + ε, on garde "
        "ε). Les corrélations hors diagonale tombent presque à zéro et les blocs sectoriels ressortent nettement.</p>"
        if mode == "bruts" else
        "<p>Sans l'effet marché, seule la diagonale reste nettement positive : ce qui relie encore deux actions, "
        "c'est surtout leur secteur. Certaines paires deviennent négatives : quand l'argent sort d'un secteur, il "
        "entre dans un autre (<b>rotation sectorielle</b>).</p>"
        "<p>Deux observations : l'<b>immobilier</b>, les <b>services publics</b> et la <b>consommation de base</b> "
        "restent liés entre eux, car ils sont tous sensibles aux taux d'intérêt (ils se comportent un peu comme des "
        "obligations). Et la <b>technologie</b> n'est presque plus corrélée à rien : l'indice étant pondéré par la "
        "taille des entreprises, les géants de la tech <i>sont</i> en grande partie « le marché ». Retirer le "
        "marché retire donc ce qu'ils partageaient avec les autres secteurs.</p>"))

# --------------------------------------------------------------------------- #
st.header("Explorer une paire", anchor=False)
syms = list(R.columns)
c1, c2 = st.columns(2)
a = c1.selectbox("Action 1", syms, index=syms.index("XOM") if "XOM" in syms else 0,
                 format_func=lambda s: f"{s} — {feat.loc[s, 'name']}")
b = c2.selectbox("Action 2", syms, index=syms.index("CVX") if "CVX" in syms else 1,
                 format_func=lambda s: f"{s} — {feat.loc[s, 'name']}")
pair = pd.DataFrame({"date": R.index, a: R[a].values, b: R[b].values})
rho = pair[a].corr(pair[b])
left, right = st.columns([1, 1.4])
with left:
    sc = alt.Chart(pair).mark_circle(size=14, opacity=0.45, color=NAVY).encode(
        x=alt.X(f"{a}:Q", title=f"rendement {a}", axis=alt.Axis(format="%")),
        y=alt.Y(f"{b}:Q", title=f"rendement {b}", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip(f"{a}:Q", format=".2%"),
                 alt.Tooltip(f"{b}:Q", format=".2%")])
    fit = sc.transform_regression(a, b).mark_line(color="#C23B3B", strokeWidth=1.5)
    chart((sc + fit).properties(title=f"Un point = un jour · ρ = {rho:.2f}"), height=330)
with right:
    roll = pair.set_index("date")[a].rolling(63).corr(pair.set_index("date")[b]).dropna()
    rf = pd.DataFrame({"date": roll.index, "corrélation": roll.values})
    line = alt.Chart(rf).mark_line(color=NAVY).encode(
        x=alt.X("date:T", title=None), y=alt.Y("corrélation:Q", title="corrélation sur 63 jours", scale=alt.Scale(domain=[-1, 1])),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("corrélation:Q", format=".2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#B9B5AD", strokeDash=[3, 3]).encode(y="y:Q")
    chart((zero + line).properties(title="La corrélation change avec le temps"), height=330)
caption("Corrélation glissante sur 63 jours de bourse (un trimestre). Exemple par défaut : Exxon et Chevron, deux "
        "pétrolières dont les cours dépendent du prix du baril.")

st.header("Les paires les plus corrélées", anchor=False)
st.dataframe(top_pairs(mode != "bruts"), hide_index=True, width="stretch",
             column_config={"corrélation": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
caption("En tête : souvent deux catégories d'actions d'une même entreprise (Alphabet GOOGL/GOOG, Fox, News Corp) — "
        "corrélation quasi parfaite, sans surprise.")
