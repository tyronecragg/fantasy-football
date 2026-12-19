import pandas as pd
import pytest

from fpl_pipeline import config, markets, odds_history as oh

WK = pd.DataFrame({"Season": "2025-2026", "Gameweek": 20, "player_id": [1, 2, 3], "Player Name": ["A", "B", "C"],
                   "Position": "MID", "Team": ["X", "X", "Y"], "F1 Opponent": ["Y", "Y", "X"],
                   "F1 Score 1+": [0.30, 0.12, None], "F1 Yellow Card": [0.2, None, None],
                   "F1 Win": [.5, .5, .2], "F1 Clean Sheet": [.4, .4, .2], "F1 Concede 2+ Goals": [.3, .3, .6],
                   "F1 Concede 4+ Goals": [None] * 3, "F1 3+ Saves": ["#VALUE!", .5, .6], "F1 6+ Saves": [None] * 3})


def test_player_market_three_versions():
    raw = pd.DataFrame({"player_name": ["A"], "match_id": ["X vs. Y"], "odds_decimal": [3.0], "note": ["rebuilt"]})
    out = oh.player_rows(WK, raw, "Score 1+").set_index("Player Name")
    assert list(out.index) == ["A", "B"]                              # C: no price, nothing saved
    assert out.loc["A", "saved_chance"] == 0.30 and out.loc["A", "raw_source"] == "rebuilt"
    want = markets.longshot_calibrate(pd.Series([1 / 3.0 / config.MARGIN_PLAYER]), knots=config.LONGSHOT_CALIBRATION)[0]
    assert out.loc["A", "corrected_chance"] == pytest.approx(want)
    assert pd.isna(out.loc["B", "raw_odds"]) and pd.isna(out.loc["B", "corrected_chance"])


def test_bookings_use_the_card_margin_and_points_multiplier():
    raw = pd.DataFrame({"match_name": ["m"], "date": [""], "player_name": ["A"], "odds_decimal": [4.0], "note": ["r"]})
    a = oh.player_rows(WK, raw, "Yellow Card").iloc[0]
    assert a["corrected_chance"] == pytest.approx(1 / 4.0 / config.MARGIN_CARD)
    assert a["points_multiplier"] == config.YELLOW_CALIBRATION


def test_team_markets():
    files = {"win_draw_win_odds.csv": pd.DataFrame({"home_team": ["X", "Y"], "away_team": ["Y", "Z"],   # second = next GW
                                                    "home_win_odds": [2.0, 9.0], "away_win_odds": [4.0, 9.0],
                                                    "draw_odds": [3.5, 9.0]}),
             "team_goals_odds.csv": pd.DataFrame({"Match": "m", "Date": "", "Team": ["X", "Y"], "Opponent": ["Y", "X"],
                                                  "Team_Over_1.5": [1.7, 2.9], "Team_Under_1.5": [2.05, 1.36],
                                                  "Team_Over_3.5": [None] * 2, "Team_Under_3.5": [None] * 2})}
    out = oh.team_rows(WK, files).set_index(["market", "Team"])
    book = 1 / 2.0 + 1 / 3.5 + 1 / 4.0
    assert out.loc[("Win", "X"), "corrected_chance"] == pytest.approx(0.5 / book)
    assert out.loc[("Win", "Y"), "corrected_chance"] == pytest.approx(0.25 / book)
    assert out.loc[("Concede 2+", "X"), "raw_odds"] == 2.9             # what Y scores is what X concedes
    assert out.loc[("Concede 2+", "X"), "raw_under"] == 1.36
    assert out.loc[("3+ Saves", "X"), "saved_chance"] == .5 and pd.isna(out.loc[("3+ Saves", "X"), "raw_odds"])
