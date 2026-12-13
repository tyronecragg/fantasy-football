import numpy as np
import pandas as pd
import numpy as np


def test_recalibrate_round_trips_between_curves():
    from fpl_pipeline import config, markets
    raw = pd.Series([0.03, 0.06, 0.12, 0.25])
    old = markets.longshot_calibrate(raw)                                     # archived under the goals curve
    new = markets.recalibrate(old, config.LONGSHOT_CALIBRATION, config.LONGSHOT_CALIBRATION_ASSIST)
    want = markets.longshot_calibrate(raw, knots=config.LONGSHOT_CALIBRATION_ASSIST)
    assert np.allclose(new, want, atol=2e-4)
    same = markets.recalibrate(want, config.LONGSHOT_CALIBRATION_ASSIST, config.LONGSHOT_CALIBRATION_ASSIST)
    assert np.allclose(same, want, atol=2e-4)


def test_assist_curve_shape_and_ranks_preserved():
    from fpl_pipeline import config, markets
    p = pd.Series([0.03, 0.06, 0.085, 0.12, 0.20, 0.40])
    goals = markets.longshot_calibrate(p)
    assists = markets.longshot_calibrate(p, knots=config.LONGSHOT_CALIBRATION_ASSIST)
    assert (assists[:4] >= goals[:4]).all() and (assists <= p + 1e-12).all()  # gentler than goals below 15%, never above raw
    assert (np.diff(assists) > 0).all()                                 # monotone
    assert abs(assists[0] / p[0] - 0.80) < 1e-9                         # light trim at the very bottom...
    assert abs(assists[2] - p[2]) < 1e-12                               # ...raw at 8-9%...
    assert abs(assists[4] / p[4] - 0.85) < 1e-9 and abs(assists[5] / p[5] - 0.85) < 1e-9   # ...x0.85 from 15% up (2026-11-18)

from fpl_pipeline import markets


def test_implied_basic_and_edges():
    odds = pd.Series([2.0, 0.0, np.nan, -1.0])
    out = markets.implied(odds, 1.05)
    assert np.isclose(out[0], 1 / 2.0 / 1.05)
    assert out[1:3].isna().all()          # zero and NaN odds -> NaN
    assert np.isclose(out[3], 1 / -1.0 / 1.05)  # negative passes through (garbage in)


def test_two_sided_normalises_margin():
    over, under = pd.Series([1.5]), pd.Series([2.5])
    out = markets.two_sided(over, under)
    assert np.isclose(out[0], (1 / 1.5) / (1 / 1.5 + 1 / 2.5))
    assert markets.two_sided(pd.Series([np.nan]), under).isna().all()


def test_f2_duplicate_guard():
    f1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    dup = f1.copy()
    distinct = f1.copy()
    distinct.loc[0, "b"] = 99
    assert len(markets._without_f1_duplicate(f1, dup, "x")) == 0
    assert len(markets._without_f1_duplicate(f1, distinct, "x")) == 2


def test_gk_saves_defaults():
    df = pd.DataFrame([["m", 1, "TeamA", "GK A", 1.62, np.nan],
                       ["m", 1, "TeamB", "GK B", np.nan, np.nan]])
    out = markets.gk_saves_market(df)
    assert np.isclose(out["prob3"][0], 1 / 1.62 / 1.05)
    assert out["prob3"][1] == 0.6   # IFERROR default
    assert (out["prob6"] == 0.0).all()


def test_concede_market_derives_missing_over_3_5_in_improved_mode():
    from fpl_pipeline.markets import concede_market
    df = pd.DataFrame({"Match": ["x", "y"], "Date": [0, 0], "Team": ["A", "B"], "Opponent": ["B", "A"],
                       "Team_Over_1.5": [1.5, 1.5], "Team_Under_1.5": [2.5, 2.5],
                       "Team_Over_3.5": [4.0, None], "Team_Under_3.5": [1.25, None]})
    parity = concede_market(df)
    assert parity["prob4"].tolist()[1] == 0.0                     # workbook IFERROR(...,0)
    improved = concede_market(df, derive_missing4=True)
    assert abs(improved["prob4"][0] - parity["prob4"][0]) < 1e-12  # real price untouched
    # p2 = (1/1.5)/(1/1.5+1/2.5) = 0.625 -> Poisson lam ~2.12 -> P(4+) ~0.165
    assert 0.15 < improved["prob4"][1] < 0.18
