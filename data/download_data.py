"""Téléchargement des données S&P 500 (à lancer une seule fois).

    python data/download_data.py              # 5 ans jusqu'à aujourd'hui
    python data/download_data.py --years 3

Produit, dans le dossier data/ :
* constituents.csv : liste des entreprises (symbole, nom, secteur GICS, sous-industrie, date d'entrée) ;
* prices.csv.gz    : cours de clôture ajustés (dividendes + splits), une colonne par action ;
* volume.csv.gz    : volumes échangés.

La colonne `^GSPC` est l'indice S&P 500 lui-même (référence « marché »).
Sources : Wikipedia (composition de l'indice) et Yahoo Finance (cours, via yfinance).
"""

from __future__ import annotations

import argparse
import io
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

DATA = Path(__file__).resolve().parent
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
INDEX = "^GSPC"
BATCH = 100


def fetch_constituents() -> pd.DataFrame:
    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0 (educational data-mining project)"},
                        timeout=60).text
    table = pd.read_html(io.StringIO(html))[0]
    df = pd.DataFrame({
        "symbol": table["Symbol"].str.replace(".", "-", regex=False),  # BRK.B -> BRK-B (format Yahoo)
        "name": table["Security"],
        "sector": table["GICS Sector"],
        "sub_industry": table["GICS Sub-Industry"],
        "date_added": table["Date added"],
    })
    return df.sort_values("symbol", ignore_index=True)


def fetch_prices(symbols: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes, volumes = [], []
    for i in range(0, len(symbols), BATCH):
        batch = symbols[i:i + BATCH]
        print(f"  lot {i // BATCH + 1}/{(len(symbols) - 1) // BATCH + 1} ({len(batch)} symboles)…", flush=True)
        raw = yf.download(batch, start=start, end=end, auto_adjust=True, progress=False, threads=True)
        closes.append(raw["Close"])
        volumes.append(raw["Volume"])
    close = pd.concat(closes, axis=1).sort_index()
    volume = pd.concat(volumes, axis=1).sort_index()

    # Les téléchargements parallèles peuvent échouer (cache SQLite de yfinance verrouillé) :
    # on relance les symboles manquants, sans threads cette fois.
    failed = [s for s in symbols if s not in close.columns or close[s].isna().all()]
    if failed:
        print(f"  nouvelle tentative pour {len(failed)} symboles (sans threads)…", flush=True)
        raw = yf.download(failed, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        retry_close, retry_volume = raw["Close"], raw["Volume"]
        if isinstance(retry_close, pd.Series):  # un seul symbole -> Series
            retry_close, retry_volume = retry_close.to_frame(failed[0]), retry_volume.to_frame(failed[0])
        close = close.drop(columns=failed, errors="ignore").join(retry_close, how="outer")
        volume = volume.drop(columns=failed, errors="ignore").join(retry_volume, how="outer")
    return close, volume


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=5)
    args = parser.parse_args()
    end = date.today()
    start = end.replace(year=end.year - args.years)

    print("1. Composition de l'indice (Wikipedia)…")
    constituents = fetch_constituents()
    constituents.to_csv(DATA / "constituents.csv", index=False)
    print(f"   {len(constituents)} entreprises, {constituents['sector'].nunique()} secteurs")

    print(f"2. Cours quotidiens {start} → {end} (Yahoo Finance)…")
    close, volume = fetch_prices(constituents["symbol"].tolist() + [INDEX], str(start), str(end))
    close = close.dropna(axis=1, how="all")
    volume = volume[close.columns]
    close.round(4).to_csv(DATA / "prices.csv.gz")
    volume.to_csv(DATA / "volume.csv.gz")
    missing = sorted(set(constituents["symbol"]) - set(close.columns))
    print(f"   {close.shape[0]} jours × {close.shape[1]} séries enregistrés"
          + (f" ; introuvables : {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
