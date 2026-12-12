import altair as alt
import pandas as pd
import streamlit as st

from sp500miner.data import INDEX
from sp500miner.rules import DOWN as ARROW_DOWN, format_items, frequent_itemsets, mine_rules, sector_returns, to_transactions
from sp500miner.ui import DOWN, NAVY, SEQ_BLUE, UP, caption, chart, get_data, hero, note

data = get_data()

hero("Fouille de données · règles d'association", "Quand un secteur chute, qui suit ?",
     "Les règles d'association (algorithmes Apriori et FP-Growth) sont nées de l'analyse des paniers de "
     "supermarché : « qui achète des pâtes achète souvent du parmesan ». On transpose l'idée à la bourse : "
     "un <b>jour</b> devient un <b>panier</b>, et les <b>articles</b> sont les secteurs qui ont fait un mouvement "
     "inhabituel ce jour-là.")

c1, c2, c3, c4, c5 = st.columns([1.3, 1, 1, 1, 1])
mode = c1.segmented_control("Rendements", ["bruts", "sans effet marché"], default="bruts") or "bruts"
k = c2.slider("Seuil k (écarts-types)", 1.0, 2.5, 1.5, 0.25,
              help="Un secteur entre dans le panier si son rendement du jour dépasse ±k écarts-types.")
minsup = c3.slider("minsup", 0.01, 0.10, 0.02, 0.005, format="%.3f")
minconf = c4.slider("minconf", 0.2, 0.9, 0.5 if mode == "bruts" else 0.3, 0.05)
algo = c5.selectbox("Algorithme", ["fp-growth", "apriori"], format_func=lambda a: "FP-Growth" if a == "fp-growth" else "Apriori")


@st.cache_data
def transactions(neutral: bool, k: float) -> pd.DataFrame:
    d = get_data()
    R = d["neutral"] if neutral else d["returns"].drop(columns=INDEX)
    return to_transactions(sector_returns(R, d["features"]["secteur"]), k)


oh = transactions(mode != "bruts", k)

# --------------------------------------------------------------------------- #
st.header("1. Des jours de bourse aux paniers", anchor=False)
idx_ret = data["returns"][INDEX].reindex(oh.index)
sample_days = idx_ret.nsmallest(5).index
sample = pd.DataFrame({
    "jour": [d.strftime("%d/%m/%Y") for d in sample_days],
    "S&P 500": idx_ret[sample_days].to_numpy(),
    "panier (articles du jour)": [format_items(oh.columns[oh.loc[d]]) or "∅" for d in sample_days],
})
st.dataframe(sample, hide_index=True, width="stretch",
             column_config={"S&P 500": st.column_config.NumberColumn(format="percent")})
caption("Les 5 pires journées de l'indice et leurs paniers. Un panier peut être vide (∅) : aucun secteur n'a "
        "bougé fortement ce jour-là.")
note(f"<p>Pour chaque secteur, on calcule son rendement quotidien moyen, puis son <b>score z</b> "
     f"(écart à la moyenne en nombre d'écarts-types). Si z &lt; −{k:g}, l'article « secteur ↓ » entre dans le "
     f"panier ; si z &gt; +{k:g}, « secteur ↑ ». On obtient {len(oh)} paniers (jours) et {oh.shape[1]} articles "
     f"possibles (11 secteurs × 2 directions). En moyenne, un panier contient {oh.sum(axis=1).mean():.1f} article(s) "
     f"et {(oh.sum(axis=1) == 0).mean():.0%} des jours sont vides.</p>")

freq = oh.mean().rename("support").rename_axis("article").reset_index()
freq["sens"] = freq["article"].str.endswith(ARROW_DOWN).map({True: "baisse", False: "hausse"})
chart(alt.Chart(freq).mark_bar(height=11).encode(
    x=alt.X("support:Q", title="support (part des jours)", axis=alt.Axis(format="%")),
    y=alt.Y("article:N", sort="-x", title=None),
    color=alt.Color("sens:N", scale=alt.Scale(domain=["hausse", "baisse"], range=[UP, DOWN]), title=None),
    tooltip=["article", alt.Tooltip("support:Q", format=".1%")]).properties(title="Fréquence de chaque article"),
    height=520)

# --------------------------------------------------------------------------- #
st.header("2. Les règles", anchor=False)
fi, rules, elapsed = mine_rules(oh, minsup, minconf, algo)
single = st.toggle("Une seule conséquence par règle", value=True,
                   help="Supprime les permutations redondantes d'un même itemset ({A,B}→{C,D}, {A}→{B,C,D}…).")
if single and not rules.empty:
    rules = rules[rules["consequents"].map(len) == 1]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Paniers (jours)", f"{len(oh)}")
m2.metric("Itemsets fréquents", f"{len(fi)}")
m3.metric("Règles", f"{len(rules)}")
m4.metric("Temps d'extraction", f"{elapsed * 1000:.1f} ms")

if rules.empty:
    st.info("Aucune règle avec ces seuils : baissez minsup ou minconf.")
else:
    view = pd.DataFrame({
        "si…": rules["antecedents"].map(format_items),
        "alors…": rules["consequents"].map(format_items),
        "support": rules["support"], "confiance": rules["confidence"],
        "lift": rules["lift"], "leverage": rules["leverage"],
    })
    st.dataframe(view, hide_index=True, width="stretch", height=380,
                 column_config={"support": st.column_config.NumberColumn(format="percent"),
                                "confiance": st.column_config.ProgressColumn(format="percentage", min_value=0, max_value=1),
                                "lift": st.column_config.NumberColumn(format="%.1f"),
                                "leverage": st.column_config.NumberColumn(format="%.4f")})
    chart(alt.Chart(view).mark_circle(size=70, opacity=0.85, stroke="white", strokeWidth=0.6).encode(
        x=alt.X("support:Q", axis=alt.Axis(format="%")), y=alt.Y("confiance:Q", axis=alt.Axis(format="%")),
        color=alt.Color("lift:Q", scale=alt.Scale(range=SEQ_BLUE[2:])),
        tooltip=["si…", "alors…", alt.Tooltip("support:Q", format=".1%"), alt.Tooltip("confiance:Q", format=".0%"),
                 alt.Tooltip("lift:Q", format=".1f")]).interactive()
        .properties(title="Chaque point est une règle"), height=320)

note("<p><b>Support</b> = part des jours où toute la règle se produit. <b>Confiance</b> = P(alors | si), la "
     "probabilité d'observer la conséquence quand la condition est vraie. <b>Lift</b> = confiance / support de la "
     "conséquence : lift = 3 signifie que la conséquence est trois fois plus probable quand la condition est "
     "vraie que d'habitude ; lift = 1 signifie aucun lien. <b>Leverage</b> = écart entre la fréquence observée "
     "et celle attendue si les deux côtés étaient indépendants.</p>", title="Lire les mesures")
if mode == "bruts":
    note("<p>En rendements bruts, les règles décrivent la <b>contagion</b> : les jours de krach, presque tous les "
         "secteurs plongent ensemble, d'où des lifts très élevés pour des règles comme {Finance ↓, Technologie ↓} → "
         "{Industrie ↓}. C'est vrai mais peu surprenant. Passez en « sans effet marché » pour voir les "
         "<b>rotations sectorielles</b> : par exemple, des jours où la technologie baisse alors que la "
         "consommation de base monte (l'argent se réfugie dans les valeurs défensives).</p>",
         title="Interprétation")
else:
    note("<p>Une fois l'effet marché retiré, les règles décrivent des <b>rotations</b> : {Technologie ↓} ↔ "
         "{Conso. de base ↑} (fuite vers les valeurs défensives), {Industrie ↑} ↔ {Matériaux ↑} (secteurs "
         "cycliques qui réagissent aux mêmes nouvelles économiques). Les confiances sont plus modestes, d'où un "
         "minconf plus bas par défaut.</p>", title="Interprétation")

# --------------------------------------------------------------------------- #
st.header("3. Apriori ou FP-Growth ?", anchor=False)


@st.cache_data
def benchmark(neutral: bool, k: float) -> pd.DataFrame:
    o = transactions(neutral, k)
    rows = []
    for s in (0.005, 0.01, 0.02, 0.05):
        for a in ("apriori", "fp-growth"):
            best = min(frequent_itemsets(o, s, a)[1] for _ in range(3))
            rows.append({"minsup": s, "algorithme": "Apriori" if a == "apriori" else "FP-Growth",
                         "itemsets": len(frequent_itemsets(o, s, a)[0]), "temps (ms)": best * 1000})
    return pd.DataFrame(rows)


bench = benchmark(mode != "bruts", k)
left, right = st.columns([1.3, 1])
with left:
    chart(alt.Chart(bench).mark_line(point=True).encode(
        x=alt.X("minsup:Q", axis=alt.Axis(format="%")), y=alt.Y("temps (ms):Q", scale=alt.Scale(type="log"),
                                                               title="temps (ms, échelle log)"),
        color=alt.Color("algorithme:N", scale=alt.Scale(range=[NAVY, "#f47230"]), title=None),
        tooltip=["algorithme", "minsup", "itemsets", alt.Tooltip("temps (ms):Q", format=".1f")]), height=260)
with right:
    st.markdown("""
Les deux algorithmes trouvent **exactement les mêmes itemsets** ; seule la méthode change :

- **Apriori** génère les candidats niveau par niveau (paires, puis triplets…) et relit la base à chaque niveau.
  Il élague grâce à la propriété d'*anti-monotonie* : si {A, B} n'est pas fréquent, aucun sur-ensemble ne l'est.
- **FP-Growth** compresse la base dans un arbre (FP-tree) et extrait les itemsets sans générer de candidats.

Avec peu d'articles (22), les deux sont instantanés ; l'écart grandit quand minsup baisse.
""")
