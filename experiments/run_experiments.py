"""Volet expérimental : résultats chiffrés et figures du rapport.

    python experiments/run_experiments.py

Écrit `reports/results.md` et `reports/figures/*.png`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sp500miner.clustering import (  # noqa: E402
    composition, correlation_distance, evaluate, hierarchical, kmeans, kmedoids, standardize,
)
from sp500miner.data import INDEX, clean_prices, load_constituents, load_prices, log_returns, market_neutral  # noqa: E402
from sp500miner.metrics import annual_return, annual_volatility, drawdown, stock_features  # noqa: E402
from sp500miner.rules import format_items, frequent_itemsets, mine_rules, sector_returns, to_transactions  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY, CONTEXT, DOWN, MUTED, GRID = "#1E3A5F", "#C9C5BC", "#C23B3B", "#6B675F", "#ECE9E3"
K = 11
report: list[str] = []

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CONTEXT,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.astype(object).iterrows():  # astype(object) : garde les entiers
        cells = []
        for c, v in row.items():
            if c in fmt:
                cells.append(fmt[c].format(v))
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save(fig, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  -> reports/figures/{name}")


def main() -> None:
    cons = load_constituents()
    raw = load_prices()
    prices = clean_prices(raw)
    r = log_returns(prices)
    rn = market_neutral(r)
    feat = stock_features(prices, r).join(cons[["name", "secteur"]])
    sec = feat["secteur"]
    idx = raw[INDEX].dropna()

    report.append("# Résultats expérimentaux — SP500 Miner\n")
    report.append("*Généré par `python experiments/run_experiments.py`.*\n")

    # ------------------------------------------------------------------ EDA
    print("[1] Données et EDA")
    r_idx = r[INDEX]
    dd = drawdown(idx)
    report.append("## 1. Données\n")
    report.append(f"- Période : {raw.index[0]:%d/%m/%Y} → {raw.index[-1]:%d/%m/%Y} ({len(raw)} jours de bourse).")
    report.append(f"- {len(cons)} entreprises dans l'indice ; **{len(feat)} retenues** après contrôle qualité "
                  f"(exclues : {', '.join(sorted(set(cons.index) - set(feat.index)))}).")
    report.append(f"- Panel commun : {prices.index[0]:%d/%m/%Y} → {prices.index[-1]:%d/%m/%Y}.")
    r_full = np.log(idx / idx.shift(1)).dropna()  # indice : toute la période
    report.append(f"- Indice (période complète) : rendement annualisé {annual_return(r_full):.1%}, volatilité {annual_volatility(r_full):.1%}, "
                  f"pire baisse {dd.min():.1%} ({dd.idxmin():%d/%m/%Y}).")
    report.append(f"- Action médiane : rendement {feat['rendement annuel'].median():.1%}, volatilité "
                  f"{feat['volatilité'].median():.1%}, excès de kurtosis {feat['kurtosis'].median():.1f} (0 pour une loi normale).\n")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    a1.plot(idx.index, idx.values, color=NAVY, lw=1.6)
    a1.set_title("S&P 500 : niveau de l'indice et baisse depuis le sommet")
    a1.set_ylabel("niveau")
    a2.fill_between(dd.index, dd.values, 0, color=DOWN, alpha=0.25, lw=0)
    a2.plot(dd.index, dd.values, color=DOWN, lw=0.8)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_ylabel("drawdown")
    save(fig, "01_indice.png")
    report.append("![indice](figures/01_indice.png)\n")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(feat["volatilité"], feat["rendement annuel"], s=14, color=CONTEXT, edgecolor="white", lw=0.3)
    tech = feat["secteur"] == "Technologie"
    ax.scatter(feat.loc[tech, "volatilité"], feat.loc[tech, "rendement annuel"], s=20, color=NAVY,
               edgecolor="white", lw=0.4, label="Technologie")
    ax.scatter([annual_volatility(r_idx)], [annual_return(r_idx)], marker="D", s=90, color=DOWN,
               edgecolor="white", label="S&P 500")
    ax.axhline(0, color=CONTEXT, ls="--", lw=1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("volatilité annualisée")
    ax.set_ylabel("rendement annualisé")
    ax.set_title("Risque et rendement des actions (gris : autres secteurs)")
    ax.legend(loc="upper right")
    save(fig, "02_risque_rendement.png")
    report.append(f"Corrélation volatilité / rendement entre actions : "
                  f"**{feat['volatilité'].corr(feat['rendement annuel']):+.2f}** — le risque n'a été que faiblement "
                  f"récompensé sur la période.\n")
    report.append("![risque](figures/02_risque_rendement.png)\n")

    sect = feat.groupby("secteur")[["volatilité", "beta", "rendement annuel", "drawdown max"]].median()
    report.append("**Médianes par secteur :**\n")
    report.append(md_table(sect.sort_values("beta").reset_index(),
                           {"volatilité": "{:.1%}", "rendement annuel": "{:+.1%}", "drawdown max": "{:.1%}",
                            "beta": "{:.2f}"}) + "\n")

    # ------------------------------------------------------------------ Corrélations
    print("[2] Corrélations")
    report.append("## 2. Corrélations\n")
    rows = []
    mats = {}
    for name, R in [("bruts", r.drop(columns=INDEX)), ("sans effet marché", rn)]:
        C = R.corr()
        s = sec.loc[C.index].to_numpy()
        same = s[:, None] == s[None, :]
        off = ~np.eye(len(C), dtype=bool)
        rows.append({"rendements": name, "moyenne": C.to_numpy()[off].mean(),
                     "même secteur": C.to_numpy()[same & off].mean(), "secteurs différents": C.to_numpy()[~same].mean()})
        names = sorted(set(s))
        mats[name] = pd.DataFrame([[C.to_numpy()[np.ix_(s == a, s == b)][(~np.eye((s == a).sum(), dtype=bool)) if a == b
                                    else slice(None)].mean() for b in names] for a in names], index=names, columns=names)
    report.append(md_table(pd.DataFrame(rows)) + "\n")
    report.append("Sans effet marché, deux faits ressortent : (1) **immobilier, services publics et consommation de base** "
                  "restent liés — ce sont des secteurs sensibles aux taux d'intérêt, qui se comportent un peu comme des "
                  "obligations ; (2) la **technologie** n'est plus corrélée à rien : l'indice étant pondéré par la "
                  "capitalisation, les géants de la tech *sont* en grande partie « le marché », et retirer le marché "
                  "retire ce qu'ils partageaient avec les autres secteurs.\n")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, (name, M) in zip(axes, mats.items()):
        im = ax.imshow(M.to_numpy(), cmap="Blues", vmin=min(0, M.to_numpy().min()), vmax=M.to_numpy().max())
        ax.set_xticks(range(len(M)), M.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(M)), M.index, fontsize=8)
        ax.grid(False)
        for i in range(len(M)):
            for j in range(len(M)):
                v = M.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 * M.to_numpy().max() else "#1B1B1F")
        ax.set_title(f"Rendements {name}", fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.75)
    save(fig, "03_correlations.png")
    report.append("![corrélations](figures/03_correlations.png)\n")

    # ------------------------------------------------------------------ Clustering co-mouvements
    print("[3] Clustering par co-mouvements")
    report.append("## 3. Clustering par co-mouvements (distance √(2(1−ρ)))\n")
    report.append(f"Comparaison à k = {K} (nombre de secteurs). Le secteur n'est jamais utilisé par les algorithmes ; "
                  "il sert uniquement à évaluer (ARI, NMI, pureté).\n")
    rows = []
    best = None
    for rname, R in [("bruts", r.drop(columns=INDEX)), ("sans effet marché", rn)]:
        D = correlation_distance(R).to_numpy()
        s = sec.loc[R.columns].to_numpy()
        for mname, fn in [("K-Medoids", lambda D: kmedoids(D, K, n_init=10, random_state=0).labels),
                          ("CAH Ward", lambda D: hierarchical(D, K, "ward")),
                          ("CAH lien moyen", lambda D: hierarchical(D, K, "average")),
                          ("CAH lien complet", lambda D: hierarchical(D, K, "complete"))]:
            lab = fn(D)
            ev = evaluate(s, lab, D=D)
            rows.append({"rendements": rname, "méthode": mname, **ev, "plus gros groupe": int(np.bincount(lab).max())})
            if rname == "sans effet marché" and mname == "CAH Ward":
                best = (lab, D, list(R.columns), s)
    report.append(md_table(pd.DataFrame(rows)) + "\n")

    curves = []
    D_n = correlation_distance(rn).to_numpy()
    s_n = sec.loc[rn.columns].to_numpy()
    for k in range(2, 21):
        for mname, lab in [("CAH Ward", hierarchical(D_n, k, "ward")),
                           ("K-Medoids", kmedoids(D_n, k, n_init=10, random_state=0).labels)]:
            curves.append({"k": k, "méthode": mname, "ARI": evaluate(s_n, lab)["ARI"]})
    curves = pd.DataFrame(curves)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for mname, color in [("CAH Ward", NAVY), ("K-Medoids", "#f47230")]:
        d = curves[curves["méthode"] == mname]
        ax.plot(d["k"], d["ARI"], marker="o", ms=4, color=color, label=mname)
    ax.axvline(K, color=CONTEXT, ls="--", lw=1)
    ax.set_xticks(range(2, 21))
    ax.set_xlabel("k")
    ax.set_ylabel("ARI vs secteurs GICS")
    ax.set_title("Accord avec les secteurs selon k (rendements sans effet marché)")
    ax.legend()
    save(fig, "04_ari_vs_k.png")
    report.append("![ARI vs k](figures/04_ari_vs_k.png)\n")

    lab, D, syms, s = best
    comp = composition(lab, s)
    sizes = comp.sum(axis=1).sort_values(ascending=False)
    comp = comp.loc[sizes.index]
    detail = []
    for c in comp.index:
        idx_c = np.flatnonzero(lab == c)
        central = syms[idx_c[D[np.ix_(idx_c, idx_c)].sum(axis=1).argmin()]]
        detail.append({"groupe": len(detail) + 1, "actions": int(sizes[c]), "secteur majoritaire": comp.loc[c].idxmax(),
                       "part": comp.loc[c].max() / sizes[c], "action la plus centrale": f"{central} ({feat.loc[central, 'name']})"})
    report.append("**Groupes trouvés (CAH Ward, sans effet marché, k = 11) :**\n")
    report.append(md_table(pd.DataFrame(detail), {"part": "{:.0%}"}) + "\n")
    share = comp.div(comp.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(comp.shape[1]), comp.columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(comp)), [f"G{i + 1} · {comp.loc[c].idxmax()} ({sizes[c]})" for i, c in enumerate(comp.index)],
                  fontsize=8.5)
    ax.grid(False)
    for i in range(comp.shape[0]):
        for j in range(comp.shape[1]):
            if comp.iat[i, j]:
                ax.text(j, i, comp.iat[i, j], ha="center", va="center", fontsize=8,
                        color="white" if share.iat[i, j] > 0.55 else "#1B1B1F")
    ax.set_title("Composition des groupes (CAH Ward, k = 11) : actions par secteur")
    save(fig, "05_composition.png")
    report.append("![composition](figures/05_composition.png)\n")

    # ------------------------------------------------------------------ K-Means profils
    print("[4] K-Means sur profils")
    report.append("## 4. Clustering des profils de risque (K-Means)\n")
    variables = ["rendement annuel", "volatilité", "beta", "drawdown max"]
    X = feat[variables]
    rows = []
    for k in range(2, 11):
        labk, _, inertia = kmeans(X, k)
        ev = evaluate(sec, labk, X=standardize(X))
        rows.append({"k": k, "inertie": inertia, "silhouette": ev["silhouette"], "ARI vs secteurs": ev["ARI"]})
    kt = pd.DataFrame(rows)
    report.append(f"Variables standardisées : {', '.join(variables)}.\n")
    report.append(md_table(kt, {"k": "{}", "inertie": "{:.0f}"}) + "\n")
    lab4, centers, _ = kmeans(X, 4)
    centers.insert(0, "actions", np.bincount(lab4))
    centers.index = range(1, len(centers) + 1)
    report.append("**Centres pour k = 4 :**\n")
    report.append(md_table(centers.reset_index(names="groupe"),
                           {"groupe": "P{}", "actions": "{}", "rendement annuel": "{:+.1%}", "volatilité": "{:.1%}",
                            "drawdown max": "{:.1%}", "beta": "{:.2f}"}) + "\n")
    report.append("L'ARI reste proche de 0 : le profil de risque ne dit presque rien du secteur. Les groupes sont des "
                  "*styles* (défensif, croissance volatile, actions en difficulté…), pas des secteurs.\n")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(kt["k"], kt["inertie"], marker="o", color=NAVY)
    a1.set_title("Méthode du coude")
    a1.set_xlabel("k")
    a1.set_ylabel("inertie")
    a2.plot(kt["k"], kt["silhouette"], marker="o", color=NAVY)
    a2.set_title("Silhouette moyenne")
    a2.set_xlabel("k")
    save(fig, "06_kmeans_k.png")
    report.append("![k-means](figures/06_kmeans_k.png)\n")

    # ------------------------------------------------------------------ Règles
    print("[5] Règles d'association")
    report.append("## 5. Règles d'association sur les mouvements sectoriels\n")
    report.append("Un jour = un panier ; article « secteur ↓ » (resp. ↑) si le rendement du secteur est inférieur à "
                  "−1,5 (resp. supérieur à +1,5) écart-type. Règles à conséquence unique.\n")
    for rname, R, minconf in [("bruts", r.drop(columns=INDEX), 0.5), ("sans effet marché", rn, 0.3)]:
        oh = to_transactions(sector_returns(R, sec), 1.5)
        fi, rules, _ = mine_rules(oh, 0.02, minconf)
        rules = rules[rules["consequents"].map(len) == 1]
        report.append(f"**Rendements {rname}** (minsup = 0,02, minconf = {minconf}) : {len(oh)} paniers, "
                      f"{len(fi)} itemsets fréquents, {len(rules)} règles. Top 8 par lift :\n")
        top = rules.head(8)
        report.append(md_table(pd.DataFrame({
            "si": top["antecedents"].map(format_items), "alors": top["consequents"].map(format_items),
            "support": top["support"], "confiance": top["confidence"], "lift": top["lift"]}),
            {"support": "{:.1%}", "confiance": "{:.0%}", "lift": "{:.1f}"}) + "\n")

    oh = to_transactions(sector_returns(r.drop(columns=INDEX), sec), 1.5)
    rows = []
    for s in (0.005, 0.01, 0.02, 0.05):
        res = {}
        for a in ("apriori", "fp-growth"):
            t = min(frequent_itemsets(oh, s, a)[1] for _ in range(5))
            fi = frequent_itemsets(oh, s, a)[0]
            res[a] = {frozenset(x) for x in fi["itemsets"]}
            rows.append({"minsup": s, "algorithme": a, "itemsets": len(fi), "temps (ms)": t * 1000})
        assert res["apriori"] == res["fp-growth"]
    report.append("**Apriori vs FP-Growth** (mêmes itemsets, vérifié) :\n")
    report.append(md_table(pd.DataFrame(rows), {"minsup": "{}", "itemsets": "{}", "temps (ms)": "{:.1f}"}) + "\n")

    out = ROOT / "reports" / "results.md"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"terminé en {time.time() - t0:.0f} s")
