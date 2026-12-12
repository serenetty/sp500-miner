import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from sp500miner.data import INDEX
from sp500miner.metrics import annual_return, annual_volatility, beta, drawdown, rolling_volatility
from sp500miner.ui import CONTEXT, DOWN, NAVY, SERIES, caption, chart, get_data, hero, note, pct

data = get_data()
cons = data["constituents"]
prices, volume = data["prices"], data["volume"]
symbols = [s for s in cons.index if s in prices.columns and prices[s].notna().sum() > 60]

hero("Analyse d'une action", "Une action à la loupe",
     "Choisissez une entreprise : on étudie son cours, ses tendances, la distribution de ses rendements "
     "et l'évolution de son risque, en la comparant toujours à l'indice.")

c1, c2 = st.columns([2, 1])
sym = c1.selectbox("Entreprise", symbols, index=symbols.index("AAPL") if "AAPL" in symbols else 0,
                   format_func=lambda s: f"{s} — {cons.loc[s, 'name']}")
horizon = c2.segmented_control("Période", ["1 an", "3 ans", "Tout"], default="Tout") or "Tout"

p = prices[sym].dropna()
if horizon != "Tout":
    p = p[p.index >= p.index[-1] - pd.DateOffset(years=int(horizon[0]))]
m = prices[INDEX].reindex(p.index)
r = np.log(p / p.shift(1)).dropna()
rm = np.log(m / m.shift(1)).reindex(r.index)

st.markdown(f'<span class="chip">{cons.loc[sym, "secteur"]}</span>'
            f'<span class="chip">{cons.loc[sym, "sub_industry"]}</span>', unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Dernier cours", f"{p.iloc[-1]:,.2f} $")
k2.metric("Performance", pct(p.iloc[-1] / p.iloc[0] - 1, signed=True),
          delta=f"indice {pct(m.iloc[-1] / m.iloc[0] - 1, signed=True)}", delta_color="off")
k3.metric("Volatilité annualisée", pct(annual_volatility(r)),
          delta=f"indice {pct(annual_volatility(rm))}", delta_color="off")
k4.metric("Pire baisse", pct(drawdown(p).min()))
k5.metric("Bêta", f"{beta(r.to_frame(), rm).iloc[0]:.2f}",
          help="Sensibilité au marché : β = 1,5 signifie +1,5 % en moyenne quand l'indice fait +1 %.")

# --------------------------------------------------------------------------- #
st.header("Cours et tendances", anchor=False)
compare = st.toggle("Comparer à l'indice (base 100)", value=False)
if compare:
    frame = pd.DataFrame({"date": p.index, sym: 100 * p / p.iloc[0], "S&P 500": 100 * m / m.iloc[0]})
    long = frame.melt("date", var_name="série", value_name="valeur")
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("valeur:Q", title="base 100", scale=alt.Scale(zero=False)),
        color=alt.Color("série:N", scale=alt.Scale(domain=[sym, "S&P 500"], range=[NAVY, CONTEXT]), title=None),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), "série:N", alt.Tooltip("valeur:Q", format=".1f")])
    chart(lines, height=340)
    caption("Base 100 : les deux séries partent de 100, ce qui permet de comparer des niveaux très différents.")
else:
    frame = pd.DataFrame({"date": p.index, "cours": p.values,
                          "moyenne 50 j": p.rolling(50).mean().values, "moyenne 200 j": p.rolling(200).mean().values})
    long = frame.melt("date", var_name="série", value_name="valeur").dropna()
    order = ["cours", "moyenne 50 j", "moyenne 200 j"]
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("valeur:Q", title="cours ($)", scale=alt.Scale(zero=False)),
        color=alt.Color("série:N", scale=alt.Scale(domain=order, range=[NAVY, SERIES[1], SERIES[2]]), title=None),
        strokeWidth=alt.condition("datum['série'] == 'cours'", alt.value(2), alt.value(1.5)),
        tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), "série:N", alt.Tooltip("valeur:Q", format=",.2f")])
    chart(lines, height=340)
    note("<p>Une <b>moyenne mobile</b> sur 50 jours est la moyenne des 50 derniers cours, recalculée chaque jour : "
         "elle lisse le bruit quotidien et montre la tendance. La moyenne 200 jours montre la tendance de fond. "
         "Quand la courbe 50 j passe au-dessus de la 200 j, les analystes parlent de « golden cross » "
         "(signal haussier) ; l'inverse est une « death cross ».</p>")

vol = volume[sym].reindex(p.index).fillna(0)
vframe = pd.DataFrame({"date": p.index, "volume": vol.values})
chart(alt.Chart(vframe).mark_bar(color=CONTEXT, cornerRadiusEnd=0).encode(
    x=alt.X("date:T", title=None), y=alt.Y("volume:Q", title="volume (titres)", axis=alt.Axis(format="~s")),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), alt.Tooltip("volume:Q", format=",")]), height=110)
caption("Volume : nombre d'actions échangées chaque jour. Les pics accompagnent les annonces (résultats, rachats…).")

# --------------------------------------------------------------------------- #
st.header("Distribution des rendements", anchor=False)
st.markdown("On ne travaille pas sur les prix mais sur les **rendements logarithmiques** "
            "rₜ = ln(Pₜ / Pₜ₋₁) : ils ne dépendent pas du niveau du prix (une hausse de 10 $ n'a pas le même "
            "sens pour une action à 20 $ et à 3 000 $) et s'additionnent dans le temps.")
mu, sd = r.mean(), r.std()
beyond = (np.abs(r - mu) > 3 * sd).sum()
expected = len(r) * 2 * stats.norm.sf(3)
left, right = st.columns([1.6, 1])
with left:
    edges = np.linspace(r.quantile(0.002), r.quantile(0.998), 60)
    counts, _ = np.histogram(r.clip(edges[0], edges[-1]), bins=edges)
    width = edges[1] - edges[0]
    hist = pd.DataFrame({"de": edges[:-1], "à": edges[1:], "jours": counts})
    grid = np.linspace(edges[0], edges[-1], 200)
    normal = pd.DataFrame({"x": grid, "jours": stats.norm.pdf(grid, mu, sd) * len(r) * width})
    bars = alt.Chart(hist).mark_bar(color=NAVY, opacity=0.85, cornerRadiusEnd=0, binSpacing=1).encode(
        x=alt.X("de:Q", bin="binned", title="rendement quotidien", axis=alt.Axis(format="%")), x2="à:Q",
        y=alt.Y("jours:Q", title="nombre de jours"),
        tooltip=[alt.Tooltip("de:Q", format=".2%"), alt.Tooltip("à:Q", format=".2%"), "jours:Q"])
    curve = alt.Chart(normal).mark_line(color=DOWN, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q", y="jours:Q")
    chart(bars + curve, height=300)
    caption("Barres : rendements observés. Pointillés : loi normale de même moyenne et même écart-type.")
with right:
    st.metric("Asymétrie (skewness)", f"{stats.skew(r):.2f}", help="0 pour une loi normale ; < 0 : grosses baisses plus "
                                                                     "fréquentes que grosses hausses.")
    st.metric("Excès de kurtosis", f"{stats.kurtosis(r):.1f}", help="0 pour une loi normale ; > 0 : queues épaisses.")
    st.metric("Jours au-delà de 3 écarts-types", f"{beyond}", delta=f"{expected:.1f} attendus si normale",
              delta_color="off")
note(f"<p>Si les rendements suivaient une loi normale, on observerait environ {expected:.1f} jours au-delà de "
     f"3 écarts-types sur cette période ; on en compte <b>{beyond}</b>. Les marchés ont des <b>queues "
     f"épaisses</b> : les événements extrêmes (krachs, annonces) sont bien plus fréquents que ne le prédit la "
     f"courbe en cloche. C'est ce que mesure le kurtosis.</p>")

# --------------------------------------------------------------------------- #
st.header("Le risque dans le temps", anchor=False)
rv = pd.DataFrame({"date": r.index, sym: rolling_volatility(r).values, "S&P 500": rolling_volatility(rm).values})
rv = rv.melt("date", var_name="série", value_name="volatilité").dropna()
chart(alt.Chart(rv).mark_line(strokeWidth=1.6).encode(
    x=alt.X("date:T", title=None), y=alt.Y("volatilité:Q", title="volatilité annualisée (21 j)", axis=alt.Axis(format="%")),
    color=alt.Color("série:N", scale=alt.Scale(domain=[sym, "S&P 500"], range=[NAVY, CONTEXT]), title=None),
    tooltip=[alt.Tooltip("date:T", format="%d/%m/%Y"), "série:N", alt.Tooltip("volatilité:Q", format=".1%")]),
    height=260)
note("<p>La volatilité est calculée sur une fenêtre glissante de 21 jours de bourse (un mois). Elle n'est pas "
     "constante : elle augmente brutalement pendant les périodes de stress puis redescend lentement. On parle de "
     "<b>regroupement de volatilité</b> : une journée agitée est souvent suivie d'autres journées agitées.</p>")

with st.expander("Comment c'est calculé"):
    st.latex(r"r_t = \ln\frac{P_t}{P_{t-1}} \qquad \sigma_{\text{an}} = \sigma_{\text{jour}}\sqrt{252} "
             r"\qquad \beta = \frac{\operatorname{cov}(r, r_{\text{marché}})}{\operatorname{var}(r_{\text{marché}})}")
    st.latex(r"\text{drawdown}_t = \frac{P_t}{\max_{s \le t} P_s} - 1")
    st.markdown("252 est le nombre moyen de jours de bourse dans une année. Les cours sont **ajustés** des "
                f"dividendes et des divisions d'actions (*splits*), sinon une division 4-pour-1 ressemblerait "
                f"à un krach de −75 %.")
