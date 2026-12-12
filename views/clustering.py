import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sp500miner.clustering import (
    classical_mds, composition, correlation_distance, evaluate, hierarchical, kmeans, kmedoids, pca_2d, standardize,
)
from sp500miner.data import INDEX
from sp500miner.ui import CONTEXT, NAVY, SEQ_BLUE, SERIES, caption, chart, get_data, hero, note

data = get_data()
feat = data["features"]

hero("Fouille de données · clustering", "Regrouper les actions sans connaître leur secteur",
     "Le clustering (classification non supervisée) regroupe des objets similaires sans étiquette préalable. "
     "On l'applique de deux façons : selon la manière dont les actions <b>bougent ensemble</b>, puis selon leur "
     "<b>profil de risque</b>. Le secteur officiel n'est jamais donné aux algorithmes : il sert uniquement à "
     "évaluer les groupes trouvés.")

METHODS = {"K-Medoids": None, "CAH — Ward": "ward", "CAH — lien moyen": "average", "CAH — lien complet": "complete"}


# --------------------------------------------------------------------------- #
# Calculs mis en cache
# --------------------------------------------------------------------------- #
@st.cache_data
def distances(neutral: bool):
    R = get_data()["neutral"] if neutral else get_data()["returns"].drop(columns=INDEX)
    D = correlation_distance(R)
    return D.to_numpy(), list(D.index)


@st.cache_data
def run(neutral: bool, method: str, k: int) -> np.ndarray:
    D, _ = distances(neutral)
    if METHODS[method] is None:
        return kmedoids(D, k, n_init=10, random_state=0).labels
    return hierarchical(D, k, METHODS[method])


@st.cache_data
def k_curve(neutral: bool, method: str) -> pd.DataFrame:
    D, syms = distances(neutral)
    sec = get_data()["features"].loc[syms, "secteur"].to_numpy()
    rows = []
    for k in range(2, 21):
        s = evaluate(sec, run(neutral, method, k), D=D)
        rows += [{"k": k, "mesure": "silhouette", "valeur": s["silhouette"]},
                 {"k": k, "mesure": "ARI (vs secteurs)", "valeur": s["ARI"]}]
    return pd.DataFrame(rows)


@st.cache_data
def mds(neutral: bool) -> np.ndarray:
    return classical_mds(distances(neutral)[0])


# --------------------------------------------------------------------------- #
tab_corr, tab_prof = st.tabs(["Co-mouvements (corrélations)", "Profils de risque (K-Means)"])

with tab_corr:
    note("<p>Distance entre deux actions : <b>d = √(2(1 − ρ))</b>, où ρ est la corrélation de leurs rendements "
         "quotidiens. d = 0 si elles évoluent parfaitement ensemble, d ≈ 1,41 si elles sont indépendantes. "
         f"On n'a qu'une matrice de distances ({len(feat)} × {len(feat)}), pas de coordonnées : K-Means ne s'applique pas, "
         "mais <b>K-Medoids</b> et la <b>CAH</b> (classification ascendante hiérarchique) si.</p>",
         title="Le principe")
    c1, c2, c3 = st.columns([1.3, 1, 1])
    method = c1.selectbox("Algorithme", list(METHODS), index=1)
    k = c2.slider("Nombre de groupes k", 2, 20, 11, help="11 = nombre de secteurs GICS.")
    neutral = c3.toggle("Retirer l'effet marché", value=True,
                        help="Travaille sur les résidus r − β·r_marché (voir page Corrélations).")

    D, syms = distances(neutral)
    sec = feat.loc[syms, "secteur"].to_numpy()
    labels = run(neutral, method, k)
    scores = evaluate(sec, labels, D=D)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ARI", f"{scores['ARI']:.2f}", help="Accord avec les secteurs, corrigé du hasard : 0 = aléatoire, 1 = parfait.")
    m2.metric("NMI", f"{scores['NMI']:.2f}", help="Information mutuelle normalisée avec les secteurs (0 à 1).")
    m3.metric("Pureté", f"{scores['pureté']:.0%}", help="Part des actions appartenant au secteur majoritaire de leur groupe.")
    m4.metric("Silhouette", f"{scores['silhouette']:.2f}", help="Cohésion/séparation des groupes (−1 à 1), sans référence aux secteurs.")

    # Composition des groupes
    comp = composition(labels, sec)
    sizes = comp.sum(axis=1)
    order_clusters = sizes.sort_values(ascending=False).index
    central = {}
    for c in comp.index:
        idx = np.flatnonzero(labels == c)
        central[c] = syms[idx[D[np.ix_(idx, idx)].sum(axis=1).argmin()]]
    names = {c: f"G{i + 1} · {comp.loc[c].idxmax()} ({sizes[c]})" for i, c in enumerate(order_clusters)}
    long = comp.rename(index=names).reset_index().melt("cluster", var_name="secteur", value_name="actions")
    long["part"] = long["actions"] / long["cluster"].map({names[c]: sizes[c] for c in comp.index})
    heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=1.5).encode(
        x=alt.X("secteur:N", title=None, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("cluster:N", sort=[names[c] for c in order_clusters], title=None),
        color=alt.Color("part:Q", title="part du groupe", scale=alt.Scale(range=SEQ_BLUE, domain=[0, 1]),
                        legend=alt.Legend(format="%", orient="right")),
        tooltip=["cluster", "secteur", "actions", alt.Tooltip("part:Q", format=".0%")])
    text = alt.Chart(long[long["actions"] > 0]).mark_text(fontSize=10).encode(
        x="secteur:N", y=alt.Y("cluster:N", sort=[names[c] for c in order_clusters]), text="actions:Q",
        color=alt.condition("datum.part > 0.55", alt.value("white"), alt.value("#1B1B1F")))
    chart((heat + text).properties(title="Composition des groupes : nombre d'actions de chaque secteur"),
          height=max(220, 34 * len(comp)))
    caption("Une ligne = un groupe trouvé par l'algorithme, nommé d'après son secteur majoritaire. Une ligne "
            "concentrée sur une seule case = le groupe a retrouvé un secteur.")

    detail = pd.DataFrame({
        "groupe": [names[c] for c in order_clusters],
        "actions": [sizes[c] for c in order_clusters],
        "secteur majoritaire": [comp.loc[c].idxmax() for c in order_clusters],
        "part": [comp.loc[c].max() / sizes[c] for c in order_clusters],
        "action la plus centrale": [f"{central[c]} — {feat.loc[central[c], 'name']}" for c in order_clusters],
    })
    st.dataframe(detail, hide_index=True, width="stretch",
                 column_config={"part": st.column_config.ProgressColumn(format="percentage", min_value=0, max_value=1)})
    caption("Action la plus centrale = celle dont la somme des distances aux autres membres est minimale "
            "(c'est le médoïde pour K-Medoids) : le meilleur représentant du groupe.")

    # Carte 2D
    st.subheader("Carte des actions", anchor=False)
    P = mds(neutral)
    pick = st.selectbox("Groupe à mettre en évidence", [names[c] for c in order_clusters])
    chosen = [c for c in order_clusters if names[c] == pick][0]
    pts = pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "symbol": syms, "entreprise": feat.loc[syms, "name"].to_numpy(),
                        "secteur": sec, "groupe": [names[c] for c in labels], "focus": labels == chosen})
    enc = dict(x=alt.X("x:Q", title="dimension 1", axis=alt.Axis(labels=False, ticks=False)),
               y=alt.Y("y:Q", title="dimension 2", axis=alt.Axis(labels=False, ticks=False)),
               tooltip=["symbol", "entreprise", "secteur", "groupe"])
    bg = alt.Chart(pts[~pts["focus"]]).mark_circle(size=26, color=CONTEXT, opacity=0.6).encode(**enc)
    fg = alt.Chart(pts[pts["focus"]]).mark_circle(size=50, color=NAVY, stroke="white", strokeWidth=0.6).encode(**enc)
    chart((bg + fg).interactive(), height=440)
    caption(f"Projection MDS : on place les {len(feat)} actions dans un plan en respectant au mieux leurs distances. "
            "Deux actions proches sur la carte évoluent de façon similaire en bourse.")

    # Choix de k
    st.subheader("Combien de groupes ?", anchor=False)
    curve = k_curve(neutral, method)
    ari_raw = evaluate(sec, run(False, method, k), D=distances(False)[0])["ARI"]
    ari_neutral = evaluate(sec, run(True, method, k), D=distances(True)[0])["ARI"]
    chart(alt.Chart(curve).mark_line(point=True).encode(
        x=alt.X("k:O", title="k"), y=alt.Y("valeur:Q", title=None),
        color=alt.Color("mesure:N", scale=alt.Scale(range=[NAVY, SERIES[1]]), title=None),
        tooltip=["k", "mesure", alt.Tooltip("valeur:Q", format=".3f")]), height=260)
    note("<p>La <b>silhouette</b> reste basse quel que soit k (≈ 0,05) : les rendements boursiers sont très "
         "bruités, les groupes se chevauchent. Ce n'est pas un échec de l'algorithme mais une propriété des "
         "données. L'<b>ARI</b> montre pourtant que les groupes retrouvent en bonne partie les secteurs.</p>"
         "<p><b>Ward</b> donne en général le meilleur accord. C'est justifié : la distance √(2(1 − ρ)) est "
         "exactement une distance euclidienne entre séries de rendements standardisées, la géométrie que Ward "
         "suppose. Le <b>lien moyen</b> et le <b>lien complet</b> produisent souvent un groupe géant et quelques "
         "groupes minuscules (effet de chaîne).</p>"
         f"<p>Effet du retrait du marché pour {method}, k = {k} : ARI {ari_raw:.2f} en rendements bruts, "
         f"{ari_neutral:.2f} sans effet marché. "
         + ("Retirer le facteur commun « marché » fait ressortir les blocs sectoriels.</p>" if ari_neutral > ari_raw
            else "Ici le retrait du marché n'aide pas : cet algorithme était déjà peu sensible au facteur commun.</p>"),
         title="Ce que montrent les résultats")

    with st.expander("Comment fonctionnent K-Medoids et la CAH"):
        st.markdown("""
**K-Medoids** (implémenté dans `sp500miner/clustering.py`) :
1. *Initialisation k-medoids++* : on choisit un premier médoïde au hasard, puis chaque suivant avec une probabilité
   proportionnelle au carré de sa distance au médoïde le plus proche (on étale les points de départ).
2. *Affectation* : chaque action rejoint le médoïde le plus proche.
3. *Mise à jour* : dans chaque groupe, le nouveau médoïde est le membre qui minimise la somme des distances aux autres.
4. On répète 2–3 jusqu'à stabilité, et on relance 10 fois pour garder la solution de coût minimal.

Contrairement au centre de K-Means (une moyenne, qui n'existe pas forcément), un médoïde est une **vraie action**.

**CAH** : on part de n groupes d'une action et on fusionne à chaque étape les deux groupes les plus proches,
jusqu'à n'en avoir plus qu'un ; on coupe ensuite l'arbre (dendrogramme) pour obtenir k groupes. La « distance
entre deux groupes » dépend du lien : *complet* = la plus grande distance entre leurs membres, *moyen* = la
moyenne, *Ward* = l'augmentation de variance intra-groupe causée par la fusion.
""")
        st.latex(r"d_{ij} = \sqrt{2\,(1-\rho_{ij})} \qquad \text{coût K-Medoids} = \sum_i d(i, m_{c(i)})")

# --------------------------------------------------------------------------- #
with tab_prof:
    note("<p>Ici chaque action est décrite par ses indicateurs (rendement, volatilité, bêta…), et on applique "
         "<b>K-Means</b>. Les variables sont d'abord <b>standardisées</b> (z-score : moyenne 0, écart-type 1), "
         "sinon une variable aux grandes valeurs, comme le kurtosis (≈ 10), écraserait les autres, comme la "
         "volatilité (≈ 0,3), dans le calcul des distances.</p>", title="Le principe")
    all_vars = ["rendement annuel", "volatilité", "beta", "drawdown max", "sharpe", "asymétrie", "kurtosis",
                "corrélation marché"]
    c1, c2 = st.columns([2.2, 1])
    variables = c1.multiselect("Variables", all_vars, default=["rendement annuel", "volatilité", "beta", "drawdown max"])
    kk = c2.slider("Nombre de groupes k", 2, 8, 4, key="k_profile")
    if len(variables) < 2:
        st.warning("Choisissez au moins deux variables.")
        st.stop()
    X = feat[variables]

    @st.cache_data
    def profile_curve(cols: tuple) -> pd.DataFrame:
        Xc = get_data()["features"][list(cols)]
        Z = standardize(Xc)
        rows = []
        for k_ in range(2, 11):
            lab, _, inertia = kmeans(Xc, k_)
            rows.append({"k": k_, "inertie": inertia, "silhouette": evaluate(lab, lab, X=Z)["silhouette"]})
        return pd.DataFrame(rows)

    labels_p, centers, _ = kmeans(X, kk)
    sc = evaluate(feat["secteur"], labels_p, X=standardize(X))
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette", f"{sc['silhouette']:.2f}")
    m2.metric("ARI vs secteurs", f"{sc['ARI']:.2f}")
    m3.metric("Taille des groupes", " · ".join(str(n) for n in np.bincount(labels_p)))

    curve = profile_curve(tuple(variables))
    left, right = st.columns(2)
    with left:
        chart(alt.Chart(curve).mark_line(point=True, color=NAVY).encode(
            x=alt.X("k:O"), y=alt.Y("inertie:Q", title="inertie intra-groupe"),
            tooltip=["k", alt.Tooltip("inertie:Q", format=".0f")]).properties(title="Méthode du coude"), height=230)
    with right:
        chart(alt.Chart(curve).mark_line(point=True, color=NAVY).encode(
            x=alt.X("k:O"), y=alt.Y("silhouette:Q", scale=alt.Scale(zero=False)),
            tooltip=["k", alt.Tooltip("silhouette:Q", format=".3f")]).properties(title="Silhouette moyenne"), height=230)
    caption("Coude : l'inertie baisse toujours quand k augmente ; on cherche le point où le gain devient faible. "
            "Silhouette : plus elle est haute, mieux les groupes sont séparés.")

    # description automatique des groupes à partir des centres standardisés
    zc = (centers - X.mean()) / X.std(ddof=0)
    desc = []
    for c in range(kk):
        traits = [f"{v} {'élevé' if zc.loc[c, v] > 0 else 'faible'}" for v in zc.columns[np.argsort(-zc.loc[c].abs().to_numpy())]
                  if abs(zc.loc[c, v]) > 0.5][:3]
        desc.append(", ".join(traits) or "proche de la moyenne")
    table = centers.copy()
    table.insert(0, "groupe", [f"P{c + 1}" for c in range(kk)])
    table.insert(1, "actions", np.bincount(labels_p, minlength=kk))
    table["caractéristiques"] = desc
    fmt = {v: st.column_config.NumberColumn(format="percent" if v in ("rendement annuel", "volatilité", "drawdown max")
                                            else "%.2f") for v in variables}
    st.dataframe(table, hide_index=True, width="stretch", column_config=fmt)
    caption("Centres des groupes (moyennes des actions du groupe, dans les unités d'origine). La colonne "
            "« caractéristiques » liste les variables qui s'écartent le plus de la moyenne (plus de 0,5 écart-type).")

    P, var = pca_2d(X)
    pts = pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "groupe": [f"P{c + 1}" for c in labels_p],
                        "symbol": X.index, "entreprise": feat["name"].to_numpy(), "secteur": feat["secteur"].to_numpy()})
    groups = [f"P{c + 1}" for c in range(kk)]
    chart(alt.Chart(pts).mark_point(filled=True, size=40, opacity=0.85).encode(
        x=alt.X("x:Q", title=f"composante 1 ({var[0]:.0%} de la variance)"),
        y=alt.Y("y:Q", title=f"composante 2 ({var[1]:.0%})"),
        color=alt.Color("groupe:N", scale=alt.Scale(domain=groups, range=SERIES[:kk]), title=None),
        shape=alt.Shape("groupe:N", scale=alt.Scale(domain=groups), title=None),
        tooltip=["symbol", "entreprise", "secteur", "groupe"]).interactive()
        .properties(title="Projection ACP des profils"), height=420)
    note(f"<p>L'<b>ACP</b> (analyse en composantes principales) résume les {len(variables)} variables en 2 axes qui "
         f"conservent {var.sum():.0%} de l'information (variance).</p>"
         f"<p>Ici l'accord avec les secteurs est très faible (ARI = {sc['ARI']:.2f}) : le <b>profil de risque</b> "
         f"d'une action ne dit presque rien de son secteur. Les groupes trouvés correspondent plutôt à des styles : "
         f"actions défensives (faible volatilité, bêta bas), actions de croissance très volatiles, actions en forte "
         f"baisse… On retrouve les secteurs par les <i>co-mouvements</i>, pas par le niveau de risque.</p>",
         title="Ce que montrent les résultats")
    with st.expander("Comment fonctionne K-Means"):
        st.markdown("""
1. Choisir k centres initiaux (*k-means++* : étalés dans l'espace).
2. Affecter chaque action au centre le plus proche (distance euclidienne sur les variables standardisées).
3. Recalculer chaque centre comme la **moyenne** des actions du groupe.
4. Répéter 2–3 jusqu'à stabilité. On relance 20 fois et on garde la solution d'inertie minimale.
""")
        st.latex(r"\text{inertie} = \sum_{i} \lVert z_i - \mu_{c(i)} \rVert^2 \qquad z = \frac{x - \bar{x}}{s}")
