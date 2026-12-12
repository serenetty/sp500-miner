import numpy as np
import pandas as pd
import pytest

from sp500miner.clustering import correlation_distance, evaluate, hierarchical, kmedoids, purity
from sp500miner.data import INDEX, clean_prices, load_constituents, load_prices, log_returns, market_neutral
from sp500miner.metrics import annual_volatility, beta, drawdown, max_drawdown
from sp500miner.rules import frequent_itemsets, mine_rules, to_transactions

rng = np.random.default_rng(0)
DATES = pd.bdate_range("2024-01-01", periods=300)


def synthetic_returns() -> pd.DataFrame:
    m = rng.normal(0, 0.01, len(DATES))
    return pd.DataFrame({INDEX: m, "A": 2 * m, "B": 0.5 * m + rng.normal(0, 0.01, len(DATES))}, index=DATES)


def test_log_returns():
    p = pd.DataFrame({"X": [100.0, 110.0, 99.0]})
    assert log_returns(p)["X"].tolist() == pytest.approx([np.log(1.1), np.log(0.9)])


def test_clean_prices_drops_sparse_and_fills_small_gaps():
    p = pd.DataFrame({"ok": np.arange(1.0, 101), "gap": np.arange(1.0, 101), "late": np.arange(1.0, 101)})
    p.loc[50:52, "gap"] = np.nan          # petit trou interne : comblé
    p.loc[:40, "late"] = np.nan           # 41 % manquants : exclu
    out = clean_prices(p)
    assert list(out.columns) == ["ok", "gap"]
    assert not out.isna().any().any()
    assert out.loc[51, "gap"] == 50.0     # dernière valeur connue


def test_beta_and_volatility():
    r = synthetic_returns()
    assert beta(r[["A"]], r[INDEX]).iloc[0] == pytest.approx(2.0)
    assert annual_volatility(r["A"]) == pytest.approx(2 * annual_volatility(r[INDEX]))


def test_drawdown():
    p = pd.Series([100.0, 120.0, 90.0, 130.0])
    assert drawdown(p).tolist() == pytest.approx([0, 0, -0.25, 0])
    assert max_drawdown(p) == pytest.approx(-0.25)


def test_market_neutral_removes_market():
    res = market_neutral(synthetic_returns())
    assert set(res.columns) == {"A", "B"}
    assert np.allclose(res["A"], 0)                                  # A = 2 × marché exactement
    assert abs(np.corrcoef(res["B"], synthetic_returns()[INDEX])[0, 1]) < 0.2


def test_correlation_distance_bounds():
    x = pd.Series(rng.normal(size=200))
    D = correlation_distance(pd.DataFrame({"a": x, "same": 3 * x + 1, "opposite": -x}))
    assert D.loc["a", "same"] == pytest.approx(0, abs=1e-7)
    assert D.loc["a", "opposite"] == pytest.approx(2)


def test_clustering_recovers_planted_groups():
    f1, f2 = rng.normal(size=(2, 400))
    R = pd.DataFrame({f"g1_{i}": f1 + 0.5 * rng.normal(size=400) for i in range(6)}
                     | {f"g2_{i}": f2 + 0.5 * rng.normal(size=400) for i in range(6)})
    D = correlation_distance(R).to_numpy()
    truth = [0] * 6 + [1] * 6
    assert purity(truth, kmedoids(D, 2, random_state=0).labels) == 1.0
    assert evaluate(truth, hierarchical(D, 2, "ward"), D=D)["ARI"] == pytest.approx(1.0)


def test_transactions_and_algorithms_agree():
    ret = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("WXYZ"))
    ret["Y"] = ret["X"] + 0.3 * rng.normal(size=500)                  # X et Y bougent ensemble
    oh = to_transactions(ret, k=1.0)
    assert {"X ↓", "X ↑"} <= set(oh.columns)
    a = {frozenset(s) for s in frequent_itemsets(oh, 0.02, "apriori")[0]["itemsets"]}
    b = {frozenset(s) for s in frequent_itemsets(oh, 0.02, "fp-growth")[0]["itemsets"]}
    assert a == b
    _, rules, _ = mine_rules(oh, 0.05, 0.5)
    top = rules.iloc[0]
    assert {next(iter(top["antecedents"]))[0], next(iter(top["consequents"]))[0]} == {"X", "Y"}


def test_bundled_data_is_consistent():
    cons, prices = load_constituents(), load_prices()
    assert INDEX in prices.columns and len(cons) > 490
    assert cons["secteur"].nunique() == 11
    assert prices.index.is_monotonic_increasing
