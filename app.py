"""SP500 Miner — exploration et fouille de données du S&P 500.

    streamlit run app.py
"""

import streamlit as st

from sp500miner.ui import setup_page

st.set_page_config(page_title="SP500 Miner", page_icon=":material/monitoring:", layout="wide")
setup_page()

pages = {
    "Explorer": [
        st.Page("views/overview.py", title="Vue d'ensemble", icon=":material/dashboard:", default=True),
        st.Page("views/stock.py", title="Analyse d'une action", icon=":material/show_chart:"),
        st.Page("views/risk.py", title="Risque et rendement", icon=":material/scatter_plot:"),
        st.Page("views/correlations.py", title="Corrélations", icon=":material/grid_on:"),
    ],
    "Fouille de données": [
        st.Page("views/clustering.py", title="Clustering", icon=":material/bubble_chart:"),
        st.Page("views/rules.py", title="Règles d'association", icon=":material/account_tree:"),
    ],
    "Projet": [
        st.Page("views/method.py", title="Méthodologie", icon=":material/menu_book:"),
    ],
}

with st.sidebar:
    st.markdown("### SP500 Miner")
    st.caption("Analyse exploratoire et fouille de données sur 5 ans de cours du S&P 500.")

st.navigation(pages, position="sidebar").run()
