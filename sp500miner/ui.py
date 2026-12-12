"""Briques communes de l'interface : données en cache, thème des graphiques, encadrés."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .data import INDEX, clean_prices, load_constituents, load_prices, load_volume, log_returns, market_neutral
from .metrics import stock_features

# --------------------------------------------------------------------------- #
# Couleurs
# --------------------------------------------------------------------------- #
NAVY = "#1E3A5F"
INK = "#1B1B1F"
MUTED = "#6B675F"
GRID = "#ECE9E3"
CONTEXT = "#C9C5BC"       # éléments de contexte (non mis en avant)
UP = "#16794F"            # hausse
DOWN = "#C23B3B"          # baisse
# Palette catégorielle (ordre fixe, testée pour le daltonisme sur les paires adjacentes)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#eef4fc", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FONT = "Inter, system-ui, sans-serif"


@alt.theme.register("sp500", enable=True)
def _altair_theme() -> alt.theme.ThemeConfig:
    return {
        "config": {
            "background": "transparent",
            "font": FONT,
            "view": {"stroke": None},
            "padding": {"top": 8, "right": 8, "bottom": 4, "left": 4},
            "title": {"font": FONT, "fontSize": 14, "fontWeight": 600, "color": INK, "anchor": "start", "offset": 12},
            "axis": {
                "labelFont": FONT, "titleFont": FONT, "labelFontSize": 11, "titleFontSize": 11,
                "labelColor": MUTED, "titleColor": MUTED, "titleFontWeight": 500,
                "gridColor": GRID, "domain": False, "tickColor": GRID, "tickSize": 4, "labelPadding": 6,
            },
            "axisX": {"grid": False, "domain": True, "domainColor": CONTEXT},
            "legend": {"labelFont": FONT, "titleFont": FONT, "labelColor": INK, "titleColor": MUTED,
                       "titleFontWeight": 500, "labelFontSize": 11, "orient": "top", "symbolSize": 80},
            "range": {"category": SERIES, "ramp": SEQ_BLUE},
            "line": {"strokeWidth": 2},
            "point": {"size": 60, "filled": True},
            "bar": {"cornerRadiusEnd": 3},
        }
    }


# --------------------------------------------------------------------------- #
# Mise en page
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
.block-container {{ max-width: 1240px; padding-top: 2.2rem; padding-bottom: 4rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
h2 {{ margin-top: 1.6rem !important; }}
.eyebrow {{ font-size: .72rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
            color: {NAVY}; margin-bottom: .2rem; }}
.lead {{ font-size: 1.06rem; line-height: 1.6; color: #45423C; max-width: 72ch; margin: .2rem 0 1.4rem; }}
.note {{ background: #FFFFFF; border: 1px solid #E4E1DA; border-left: 3px solid {NAVY}; border-radius: 8px;
         padding: .9rem 1.1rem; margin: .4rem 0 1.2rem; line-height: 1.55; color: #2B2926; font-size: .95rem; }}
.note b.title {{ display: block; font-size: .7rem; letter-spacing: .12em; text-transform: uppercase;
                 color: {NAVY}; margin-bottom: .35rem; }}
.note p {{ margin: 0 0 .4rem; }} .note p:last-child {{ margin-bottom: 0; }}
[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid #E4E1DA; border-radius: 10px;
                            padding: 14px 16px 12px; }}
[data-testid="stMetricLabel"] p {{ font-size: .78rem; color: {MUTED}; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-size: 1.55rem; font-weight: 600; color: {INK}; }}
[data-testid="stSidebarNav"] a span {{ font-size: .92rem; }}
[data-testid="stExpander"] details {{ background: #FFFFFF; border-color: #E4E1DA; }}
.caption {{ color: {MUTED}; font-size: .82rem; margin-top: -.4rem; }}
.chip {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: .8rem; font-weight: 500;
         background: #E8EEF5; color: {NAVY}; margin: 0 4px 4px 0; }}
.up {{ color: {UP}; font-weight: 600; }} .down {{ color: {DOWN}; font-weight: 600; }}
footer {{ visibility: hidden; }}
</style>
"""


def setup_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, lead: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def note(body: str, title: str = "À retenir") -> None:
    """Encadré pédagogique (le corps accepte du HTML simple : <p>, <b>, <i>)."""
    st.markdown(f'<div class="note"><b class="title">{title}</b>{body}</div>', unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f'<p class="caption">{text}</p>', unsafe_allow_html=True)


def chart(c, height: int | None = None) -> None:
    """Affiche un graphique Altair avec notre thème (et non celui de Streamlit)."""
    if height:
        c = c.properties(height=height)
    st.altair_chart(c, theme=None, width="stretch")


def pct(x: float, digits: int = 1, signed: bool = False) -> str:
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


# --------------------------------------------------------------------------- #
# Données (calculées une seule fois, partagées par toutes les pages)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Chargement des données…")
def get_data() -> dict:
    constituents = load_constituents()
    prices = load_prices()
    clean = clean_prices(prices)
    returns = log_returns(clean)
    features = stock_features(clean, returns)
    features = features.join(constituents[["name", "secteur"]])
    return {
        "constituents": constituents,
        "prices": prices,
        "volume": load_volume(),
        "clean": clean,
        "returns": returns,
        "neutral": market_neutral(returns),
        "features": features,
    }


def index_series(data: dict) -> pd.Series:
    return data["prices"][INDEX].dropna()
