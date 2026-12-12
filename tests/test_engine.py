"""Reproduces the notebook's held-out result for PSG-M on Telco (recall 0.639, precision 0.525, 3 rules)."""
from src import data, engine


def test_psgm_matches_notebook():
    X, y = data.load("Telco")
    r = engine.run(X, y, engine.Config())
    m = r["results"]["PSG-M"]
    assert m["rules"] == 3
    assert abs(m["recall"] - 0.639) < 0.002 and abs(m["precision"] - 0.525) < 0.002
    assert abs(r["tau"] - 0.531) < 0.001
