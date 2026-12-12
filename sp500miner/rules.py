"""Règles d'association sur les mouvements sectoriels.

Transformation des cours en « paniers » :
* une transaction = un jour de bourse ;
* un item = un secteur qui a fait un mouvement inhabituel ce jour-là :
  « Énergie ↓ » si le rendement du secteur est inférieur à −k écarts-types,
  « Énergie ↑ » s'il est supérieur à +k écarts-types.

Apriori / FP-Growth extraient ensuite les combinaisons fréquentes, puis les
règles {Énergie ↓} → {Matériaux ↓} avec support, confiance, lift, leverage.
"""

from __future__ import annotations

import time

import pandas as pd

UP, DOWN = "↑", "↓"


def sector_returns(log_ret: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Rendement quotidien moyen (équipondéré) de chaque secteur."""
    common = [s for s in log_ret.columns if s in sectors.index]
    return log_ret[common].T.groupby(sectors[common]).mean().T


def to_transactions(sector_ret: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Encodage one-hot des mouvements « forts » (|z| > k) : jours × items."""
    z = (sector_ret - sector_ret.mean()) / sector_ret.std()
    up = (z > k).add_suffix(f" {UP}")
    down = (z < -k).add_suffix(f" {DOWN}")
    return pd.concat([up, down], axis=1).astype(bool)


def frequent_itemsets(onehot: pd.DataFrame, min_support: float, algorithm: str = "fp-growth"):
    from mlxtend.frequent_patterns import apriori, fpgrowth

    fn = fpgrowth if algorithm == "fp-growth" else apriori
    t0 = time.perf_counter()
    fi = fn(onehot, min_support=min_support, use_colnames=True)
    return fi, time.perf_counter() - t0


def mine_rules(onehot: pd.DataFrame, min_support: float = 0.03, min_confidence: float = 0.5,
               algorithm: str = "fp-growth") -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Itemsets fréquents + règles (confiance >= min_confidence), triées par lift."""
    from mlxtend.frequent_patterns import association_rules

    fi, elapsed = frequent_itemsets(onehot, min_support, algorithm)
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    if fi.empty or fi["itemsets"].map(len).max() < 2:
        return fi, pd.DataFrame(columns=cols), elapsed
    rules = association_rules(fi, num_itemsets=len(onehot), metric="confidence", min_threshold=min_confidence)
    rules = rules[cols].sort_values(["lift", "confidence"], ascending=False, ignore_index=True)
    return fi, rules, elapsed


def format_items(items) -> str:
    return ", ".join(sorted(items))
