"""Indicateurs financiers utilisés pour l'EDA et comme variables de clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import INDEX, TRADING_DAYS


def annual_return(log_ret: pd.Series | pd.DataFrame):
    """Rendement annualisé (géométrique) : exp(moyenne des log-rendements × 252) − 1."""
    return np.exp(log_ret.mean() * TRADING_DAYS) - 1


def annual_volatility(log_ret):
    """Volatilité annualisée : écart-type quotidien × √252."""
    return log_ret.std() * np.sqrt(TRADING_DAYS)


def drawdown(prices: pd.Series | pd.DataFrame):
    """Baisse depuis le plus haut précédent, en % (0 = au sommet)."""
    return prices / prices.cummax() - 1


def max_drawdown(prices):
    return drawdown(prices).min()


def beta(log_ret: pd.DataFrame, market: pd.Series) -> pd.Series:
    """β = cov(r_action, r_marché) / var(r_marché)."""
    m = market - market.mean()
    return log_ret.sub(log_ret.mean()).mul(m, axis=0).sum() / (m ** 2).sum()


def rolling_volatility(log_ret, window: int = 21):
    """Volatilité annualisée sur fenêtre glissante (21 jours ≈ 1 mois de bourse)."""
    return log_ret.rolling(window).std() * np.sqrt(TRADING_DAYS)


def stock_features(prices: pd.DataFrame, log_ret: pd.DataFrame) -> pd.DataFrame:
    """Tableau « une ligne par action » des indicateurs de risque et de rendement."""
    stocks = [c for c in log_ret.columns if c != INDEX]
    r = log_ret[stocks]
    ann_ret = annual_return(r)
    ann_vol = annual_volatility(r)
    return pd.DataFrame({
        "rendement annuel": ann_ret,
        "volatilité": ann_vol,
        "sharpe": ann_ret / ann_vol,   # taux sans risque supposé nul (simplification)
        "beta": beta(r, log_ret[INDEX]),
        "drawdown max": max_drawdown(prices[stocks]),
        "asymétrie": r.skew(),
        "kurtosis": r.kurt(),          # excès de kurtosis : 0 pour une loi normale
        "corrélation marché": r.corrwith(log_ret[INDEX]),
    })
