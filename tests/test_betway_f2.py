"""betway.py two-gameweek scrape: the current gameweek fills the F1 files, the next fills
the *_f2 files, and player props are never scraped for F2 (the pipeline model-projects
them). Also guards the team-goals column order that concede_market() reads positionally.
"""
import importlib.util
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("betway", os.path.join(ROOT, "tools", "betway.py"))
betway = importlib.util.module_from_spec(spec)
sys.modules["betway"] = betway
spec.loader.exec_module(betway)

from fpl_pipeline import markets  # noqa: E402

# Betway prices each side's goal total separately as "<Team> Total (X.5)"; the line is in the
# market NAME, the selection is 'Over '/'Under ' (Betway sends stray spaces the parser strips).
_CANNED = {
    "e1": [("Arsenal Total (1.5)", "Over ", "", 1.90), ("Arsenal Total (1.5)", "Under ", "", 1.90),
           ("Arsenal Total (3.5)", "Over ", "", 6.00), ("Arsenal Total (3.5)", "Under ", "", 1.12),
           ("Aston Villa Total (1.5)", "Over ", "", 3.00), ("Aston Villa Total (1.5)", "Under ", "", 1.35),
           ("Aston Villa Total (3.5)", "Over ", "", 9.00), ("Aston Villa Total (3.5)", "Under ", "", 1.05),
           ("Arsenal To Keep A Clean Sheet", "Yes", "", 1.90),
           ("Arsenal To Keep A Clean Sheet", "No", "", 1.80),
           ("Aston Villa To Keep A Clean Sheet", "Yes", "", 3.20),
           ("Aston Villa To Keep A Clean Sheet", "No", "", 1.30),
           ("Anytime Goalscorer", "Saka, Bukayo", "", 2.50),
           ("Player 1+ Assists", "Saka, Bukayo", "", 3.50)],
    "e2": [("Chelsea Total (1.5)", "Over ", "", 1.80), ("Chelsea Total (1.5)", "Under ", "", 1.95),
           ("Chelsea Total (3.5)", "Over ", "", 5.00), ("Chelsea Total (3.5)", "Under ", "", 1.15),
           ("Everton Total (1.5)", "Over ", "", 3.30), ("Everton Total (1.5)", "Under ", "", 1.30),
           ("Everton Total (3.5)", "Over ", "", 9.50), ("Everton Total (3.5)", "Under ", "", 1.04),
           ("Chelsea To Keep A Clean Sheet", "Yes", "", 1.95),
           ("Chelsea To Keep A Clean Sheet", "No", "", 1.75),
           ("Everton To Keep A Clean Sheet", "Yes", "", 3.40),
           ("Everton To Keep A Clean Sheet", "No", "", 1.28),
           ("Anytime Goalscorer", "Palmer, Cole", "", 2.10)],   # must NOT reach the F1 files
}
_ROWS = [("e1", "Arsenal vs. Aston Villa", "2026-08-21T19:00:00"),
         ("e2", "Chelsea vs. Everton", "2026-08-28T19:00:00")]
_GW_OF = {"Arsenal vs. Aston Villa": "f1", "Chelsea vs. Everton": "f2"}


def _collect(monkeypatch):
    monkeypatch.setattr(betway, "markets_for", lambda event_id, **kw: event_id)
    monkeypatch.setattr(betway, "selections", lambda payload: _CANNED[payload])
    monkeypatch.setattr(betway.time, "sleep", lambda *a, **k: None)
    out, _ = betway.collect(_ROWS, _GW_OF, delay=0)
    return out


def test_assign_f1_f2_splits_first_ten_next_ten():
    fake = [(f"x{i}", f"M{i}", f"2026-08-{21 if i < 10 else 28}T19:00:00") for i in range(20)]
    gw_of, ordered = betway.assign_f1_f2(fake)
    assert sum(v == "f1" for v in gw_of.values()) == 10
    assert sum(v == "f2" for v in gw_of.values()) == 10
    assert [m for _, m, _ in ordered][:10] == [f"M{i}" for i in range(10)]   # F1 block first


def test_only_one_gameweek_leaves_f2_empty():
    ten = [(f"x{i}", f"M{i}", "2026-08-21T19:00:00") for i in range(10)]
    gw_of, ordered = betway.assign_f1_f2(ten)
    assert all(v == "f1" for v in gw_of.values())
    assert len(ordered) == 10


def test_f2_player_props_never_scraped(monkeypatch):
    out = _collect(monkeypatch)
    assert set(out["score1"]["match_id"]) == {"Arsenal vs. Aston Villa"}
    assert "Cole Palmer" not in set(out["score1"]["player_name"])


def test_team_markets_routed_to_f2_files(monkeypatch):
    out = _collect(monkeypatch)
    assert len(out["team_goals"]) == 2 and len(out["team_goals_f2"]) == 2      # both perspectives
    assert len(out["clean_sheet"]) == 2 and len(out["clean_sheet_f2"]) == 2
    assert set(out["clean_sheet_f2"]["team_name"]) == {"Chelsea", "Everton"}


def test_ladder_rescale_is_pooled_across_fixtures(monkeypatch):
    # Two fixtures with DIFFERENT per-match factors (F1=1.25, F2=1.5). A ladder-only player in
    # F1 must be rescaled by the POOLED factor (~1.364), not F1's own 1.25 — proving the shrink
    # is measured across all fixtures, not match-by-match.
    def fixed(i): return ("Anytime Goalscorer", f"Sur{i}, For", "", 2.0)
    def rung(i, odds): return ("Player Goals (Incl. Overtime)", f"Sur{i}, For 1+", "", odds)
    m1, m2 = "Team A vs. Team B", "Team C vs. Team D"
    canned = {
        "e1": [fixed(i) for i in range(8)] + [rung(i, 2.5) for i in range(8)]
              + [("Player Goals (Incl. Overtime)", "Xsur, Xfor 1+", "", 5.0)]     # ladder-only 1+
              + [("Player Goals (Incl. Overtime)", "Ysur, Yfor 2+", "", 8.0)],    # 2+ rung
        "e2": [fixed(i) for i in range(8, 16)] + [rung(i, 3.0) for i in range(8, 16)],
    }
    monkeypatch.setattr(betway, "markets_for", lambda event_id, **kw: event_id)
    monkeypatch.setattr(betway, "selections", lambda p: canned[p])
    monkeypatch.setattr(betway.time, "sleep", lambda *a, **k: None)
    rows = [("e1", m1, "2026-08-21T19:00:00"), ("e2", m2, "2026-08-22T14:00:00")]
    out, _ = betway.collect(rows, {m1: "f1", m2: "f1"}, delay=0)

    pooled = (16 * 0.5) / (8 / 2.5 + 8 / 3.0)              # ~1.3636, spanning 1.25..1.5
    s1 = out["score1"]
    x = s1[s1["player_name"] == "Xfor Xsur"]
    assert len(x) == 1
    assert abs(x["odds_decimal"].iloc[0] - round(5.0 / pooled, 2)) < 0.02   # NOT 5.0/1.25=4.00
    # the 2+ rung has no fixed anchor -> it inherits the 1+ pooled factor, not left at 1.0
    y = out["score2"][out["score2"]["player_name"] == "Yfor Ysur"]
    assert len(y) == 1
    assert abs(y["odds_decimal"].iloc[0] - round(8.0 / pooled, 2)) < 0.02    # NOT 8.00 (un-rescaled)


def _f1_opponent_col():
    """The first 'GW* Opponent' column in the live fixtures.csv — gameweek-agnostic, so these
    tests pass whatever gameweek the window is currently rolled to."""
    import os

    import pandas as pd

    from fpl_pipeline import config
    cols = pd.read_csv(os.path.join(config.INPUTS_DIR, "fixtures.csv"), nrows=0).columns
    return next(c for c in cols if c.endswith("Opponent"))


def test_crosscheck_silent_when_split_matches_schedule(capsys):
    sched = betway._scheduled_pairings(_f1_opponent_col())
    assert sched, "inputs/fixtures.csv should carry a first-gameweek Opponent column"
    rows = [(f"e{i}", f"{sorted(p)[0]} vs. {sorted(p)[1]}", "2026-08-21T19:00:00")
            for i, p in enumerate(sched)]
    betway.crosscheck_split(rows, [])
    assert "WARNING" not in capsys.readouterr().out


def test_crosscheck_warns_on_wrong_gameweek_fixture(capsys):
    sched = betway._scheduled_pairings(_f1_opponent_col())
    # Two teams from DIFFERENT F1 matches are never a real pairing this gameweek.
    pairs = [sorted(p) for p in sched]
    wrong = (pairs[0][0], pairs[1][0])
    assert frozenset(wrong) not in sched
    betway.crosscheck_split([("e0", f"{wrong[0]} vs. {wrong[1]}", "2026-08-21T19:00:00")], [])
    out = capsys.readouterr().out
    assert "WARNING" in out and wrong[0] in out


def test_team_goals_column_order_matches_concede_market(monkeypatch):
    out = _collect(monkeypatch)
    cols = list(out["team_goals"].columns)
    # concede_market reads cols 4-5 as the 2+ line and 6-7 as the 4+ line, positionally.
    assert cols[4:8] == ["Team_Over_1.5", "Team_Under_1.5", "Team_Over_3.5", "Team_Under_3.5"]
    cm = markets.concede_market(out["team_goals"])
    assert {"Arsenal", "Aston Villa"} <= set(cm["team"])          # both sides, not just away
    assert (cm["prob4"] < cm["prob2"]).all()                     # 4+ rarer than 2+ (bug: equal)


def test_assign_by_schedule_ignores_leftover_and_later_matches():
    f1 = {frozenset(("Arsenal", "Chelsea")), frozenset(("Leeds", "Fulham"))}
    f2 = {frozenset(("Arsenal", "Leeds")), frozenset(("Chelsea", "Fulham"))}
    rows = [("e0", "Hull City vs. Brighton", "2026-11-22T14:00:00"),      # leftover from the GW in play
            ("e1", "Arsenal vs. Chelsea", "2026-11-28T15:00:00"),
            ("e2", "Leeds United vs. Fulham FC", "2026-11-28T15:00:00"),
            ("e3", "Chelsea vs. Fulham FC", "2026-12-02T19:30:00"),
            ("e4", "Spurs vs. Everton FC", "2026-12-05T15:00:00")]          # a later gameweek
    gw_of, ordered = betway.assign_by_schedule(rows, f1, f2)
    assert [m for _, m, _ in ordered] == ["Arsenal vs. Chelsea", "Leeds United vs. Fulham FC", "Chelsea vs. Fulham FC"]
    assert gw_of == {"Arsenal vs. Chelsea": "f1", "Leeds United vs. Fulham FC": "f1", "Chelsea vs. Fulham FC": "f2"}


def test_assign_by_schedule_tags_the_gameweek_after_next_as_f3():
    f1 = {frozenset(("Arsenal", "Chelsea"))}
    f2 = {frozenset(("Chelsea", "Fulham"))}
    f3 = {frozenset(("Spurs", "Everton"))}
    rows = [("e1", "Arsenal vs. Chelsea", "2026-11-28T15:00:00"),
            ("e3", "Chelsea vs. Fulham FC", "2026-12-02T19:30:00"),
            ("e4", "Spurs vs. Everton FC", "2026-12-05T15:00:00"),
            ("e5", "Leeds United vs. Hull City", "2026-12-12T15:00:00")]     # beyond F3: ignored
    gw_of, ordered = betway.assign_by_schedule(rows, f1, f2, f3)
    assert gw_of == {"Arsenal vs. Chelsea": "f1", "Chelsea vs. Fulham FC": "f2", "Spurs vs. Everton FC": "f3"}
    assert [m for _, m, _ in ordered][-1] == "Spurs vs. Everton FC"


def test_f3_market_empty_file_gives_empty_lookup_frames():
    sb = {"f3_clean_sheet": pd.DataFrame(), "f3_team_goals": pd.DataFrame()}
    cs = markets._f3_market(sb, "f3_clean_sheet", markets.clean_sheet_market)
    con = markets._f3_market(sb, "f3_team_goals", lambda d: markets.concede_market(d))
    assert cs.empty and list(cs.columns) == ["team", "prob"]
    assert con.empty and list(con.columns) == ["team", "prob2", "prob4"]
