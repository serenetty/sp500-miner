"""Chargement, contrôle qualité et prétraitement des données S&P 500."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
INDEX = "^GSPC"
TRADING_DAYS = 252

# Secteurs GICS en français (noms courts pour les graphiques)
SECTOR_FR = {
    "Information Technology": "Technologie",
    "Communication Services": "Communication",
    "Consumer Discretionary": "Conso. discrétionnaire",
    "Consumer Staples": "Conso. de base",
    "Energy": "Énergie",
    "Financials": "Finance",
    "Health Care": "Santé",
    "Industrials": "Industrie",
    "Materials": "Matériaux",
    "Real Estate": "Immobilier",
    "Utilities": "Services publics",
}


def load_constituents() -> pd.DataFrame:
    df = pd.read_csv(DATA / "constituents.csv").set_index("symbol")
    df["secteur"] = df["sector"].map(SECTOR_FR).fillna(df["sector"])
    return df


def load_prices() -> pd.DataFrame:
    """Cours de clôture ajustés (lignes = jours, colonnes = symboles, + ^GSPC)."""
    return pd.read_csv(DATA / "prices.csv.gz", index_col=0, parse_dates=True)


def load_volume() -> pd.DataFrame:
    return pd.read_csv(DATA / "volume.csv.gz", index_col=0, parse_dates=True)


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par série : premier jour coté, part de valeurs manquantes, trous internes."""
    rows = []
    for sym in prices.columns:
        s = prices[sym]
        first = s.first_valid_index()
        rows.append({
            "symbol": sym,
            "premier jour": first.date() if first is not None else None,
            "manquants": float(s.isna().mean()),
            "trous internes": int(s.loc[first:].isna().sum()) if first is not None else len(s),
        })
    return pd.DataFrame(rows).set_index("symbol")


def clean_prices(prices: pd.DataFrame, max_missing: float = 0.05, max_gap: int = 5) -> pd.DataFrame:
    """Prépare un panel complet pour les analyses multi-actions.

    1. supprime les séries avec plus de `max_missing` de valeurs manquantes
       (introductions en bourse / scissions récentes, données cassées) ;
    2. comble les petits trous internes (<= `max_gap` jours) avec la dernière valeur
       connue : on ne propage jamais une valeur vers le futur au-delà de quelques jours ;
    3. supprime les jours où il manque encore des valeurs (début de période).
    """
    keep = prices.columns[prices.isna().mean() <= max_missing]
    out = prices[keep].ffill(limit=max_gap)
    return out.dropna(how="any")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Rendements logarithmiques quotidiens r_t = ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def market_neutral(returns: pd.DataFrame, index: str = INDEX) -> pd.DataFrame:
    """Retire le « facteur marché » : résidus de la régression r_i = a + b * r_marché + e.

    Toutes les actions montent et baissent avec le marché ; ce mouvement commun
    écrase les différences entre secteurs. Les résidus ne gardent que ce qui est
    propre à chaque action (et à son secteur).
    """
    m = returns[index]
    stocks = returns.drop(columns=index)
    mc = m - m.mean()
    beta = stocks.sub(stocks.mean()).mul(mc, axis=0).sum() / (mc ** 2).sum()
    return stocks.sub(stocks.mean()) - np.outer(mc, beta)
