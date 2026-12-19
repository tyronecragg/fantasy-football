import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import backfill_raw_odds as b  # noqa: E402
from fpl_pipeline import config, markets  # noqa: E402

ODDS = pd.Series([1.45, 2.96, 3.35, 6.5, 13.0, 34.0, 81.0])


@pytest.mark.parametrize("knots,margin", [(config.LONGSHOT_CALIBRATION, 1.05), (config.LONGSHOT_CALIBRATION_ASSIST, 1.05),
                                          ([], 1.05), ([], config.MARGIN_CARD)])
def test_genuine_recovers_the_quoted_price(knots, margin):
    prob = markets.longshot_calibrate(markets.implied(ODDS, margin), knots=knots)
    assert list(b.genuine(prob, knots, margin)) == list(ODDS)


def test_a_chance_that_was_never_a_price_is_dropped():
    # 1/(p x 1.05) = 80.001: within the old loose tolerance of 80.00, but not a quoted price
    assert b.genuine(pd.Series([1 / 80.001 / 1.05]), []).isna().all()


def test_week_conversions():
    assert b._knots("goalscorer", "2026-2027", 2) == config.LONGSHOT_CALIBRATION
    assert b._knots("assist", "2026-2027", 2) == config.ASSIST_CURVE_REGIMES[0][3]
    assert b._knots("assist", "2026-2027", 11) == config.LONGSHOT_CALIBRATION_ASSIST
    assert b._knots("goalscorer", "2025-2026", 20) == [] == b._knots("booking", "2026-2027", 2)
    assert b._margin("booking", "2025-2026") == config.MARGIN_PLAYER
    assert b._margin("booking", "2026-2027") == config.MARGIN_CARD


def test_over_under_pair():
    over, under = 2.87, 1.36                                   # book 1.084
    p = (1 / over) / (1 / over + 1 / under)
    assert b.over_under(p, "1.5") == (over, under)
    assert b.over_under(p, "1.5", over=over) == (over, under)
    assert pd.isna(b.over_under(0.123456789, "1.5")[0])        # not a ratio of two prices
    assert pd.isna(b.over_under(None, "1.5")[0])


def _week(**extra):
    return pd.DataFrame({"Player Name": ["A", "B"], "Team": ["X", "Y"], "F1 Venue": ["H", "A"],
                         "F1 Opponent": [None, None], **extra})


def test_last_season_matches_are_paired_by_mirrored_win_chances():
    h, a = 1 / 2.0 / config.MARGIN_WDW, 1 / 3.5 / config.MARGIN_WDW
    wk = _week(**{"F1 Win": [h, a], "F1 Opponent Win": [a, h]})
    fx = pd.DataFrame({"Gameweek": [None], "home_team": ["X"], "away_team": ["Y"]})
    f = b.week_fixtures(wk, fx, "2025-2026", 16)
    assert f[["home_team", "away_team", "home_win_odds", "away_win_odds"]].values.tolist() == [["X", "Y", 2.0, 3.5]]


def test_rebuilt_players_use_the_scraped_layout_and_are_labelled():
    wk = _week(**{"F1 Score 1+": [markets.implied(pd.Series([3.0]), 1.05)[0], 0.123456]})
    out, n = b.rebuild_players(wk, "goalscorer", "2025-2026", 20, {"X": "X vs. Y"})
    assert n == 2 and out.values.tolist() == [["A", "X vs. Y", 3.0, b.REBUILT_NOTE]]
    assert list(out.columns) == ["player_name", "match_id", "odds_decimal", "note"]
