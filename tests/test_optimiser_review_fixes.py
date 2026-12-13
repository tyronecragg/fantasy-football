"""Regressions from the 2026-12-13 optimisation.py review."""
import pandas as pd
import pytest

pulp = pytest.importorskip("pulp")  # optimisers run under the PuLP venv (env/Scripts/python)

import optimisation as og
from tests.test_optimiser_bench_slots import _squad_df


def _rebuy_leaves(tmp_path, monkeypatch, m1_market):
    # M1 blanks F1 then is great; outsider Y (same price as M1's SELL price) is great in F1 only.
    # Bought at 5.0, M1 sells for 7.0 when his market price is 9.0 - so buying him back costs 9.0.
    df = _squad_df()
    for f in ("F2 XP", "F3 XP"):
        df[f] = df["F1 XP"]
    df.loc[df["Player Name"] == "M1", ["F1 XP", "F2 XP", "F3 XP"]] = [0.0, 6.0, 6.0]
    df = pd.concat([df, pd.DataFrame({"Player Name": ["Y"], "Position": ["MID"],
                                      "F1 XP": [8.0], "F2 XP": [0.0], "F3 XP": [0.0]})], ignore_index=True)
    df["Team"] = [f"T{i}" for i in range(len(df))]
    df["Cost"] = 5.0
    df.loc[df["Player Name"] == "M1", "Cost"] = m1_market
    df.loc[df["Player Name"] == "Y", "Cost"] = 7.0
    (tmp_path / "outputs").mkdir()
    (tmp_path / "inputs").mkdir()
    src = tmp_path / "outputs" / "m.csv"
    df.to_csv(src, index=False)
    pd.DataFrame({"Player": list(df["Player Name"][:15]), "purchase_price": 5.0}).to_csv(
        tmp_path / "inputs" / "purchase_prices.csv", index=False)
    got = {}
    monkeypatch.setattr(og, "_print_top_plans", lambda leaves, *a: got.setdefault("leaves", leaves))
    og.transfer_timing_check(str(src), list(df["Player Name"][:15]), lookahead_gws=3, free_transfers=2,
                             max_per_gw=1, num_fixtures=3, ownership_weights=[1, 1, 1],
                             reliability_weights=[1, 1, 1], lookahead_solutions=5, min_rebuy_gap=1)
    return got["leaves"]


def _rebuys_m1(plan):
    sold = set()
    for _, (out, inn) in plan:
        if "M1" in inn and "M1" in sold:
            return True
        sold |= set(out)
    return False


def test_buy_back_is_charged_market_price_not_sell_price(tmp_path, monkeypatch):
    # Sell M1 (7.0) for Y (7.0), then Y (7.0) back for M1: affordable only if M1 is wrongly charged
    # his sell price. At market (9.0) with £0 bank, the swap-back must never appear.
    leaves = _rebuy_leaves(tmp_path, monkeypatch, m1_market=9.0)
    assert leaves and not any(_rebuys_m1(leaf["plan"]) for leaf in leaves)


def _gate_pool(tmp_path):
    # 15-man squad + outsider X who is far better than the weakest forward in every week.
    df = _squad_df()
    df["F2 XP"] = df["F1 XP"]
    df = pd.concat([df, pd.DataFrame({"Player Name": ["X"], "Position": ["FWD"],
                                      "F1 XP": [6.0], "F2 XP": [6.0]})], ignore_index=True)
    df["Team"] = [f"T{i}" for i in range(len(df))]
    df["Cost"] = 5.0
    (tmp_path / "outputs").mkdir()
    (tmp_path / "inputs").mkdir()
    src = tmp_path / "outputs" / "m.csv"
    df.to_csv(src, index=False)
    pd.DataFrame({"Player": list(df["Player Name"][:15]), "purchase_price": 5.0}).to_csv(
        tmp_path / "inputs" / "purchase_prices.csv", index=False)
    return str(src), list(df["Player Name"][:15])


@pytest.mark.parametrize("value_weight", [0.0, 1.0])
def test_gain_gate_ignores_value_weight(tmp_path, value_weight):
    # The gate compares XP with the hold baseline; with value_weight on it used to also subtract
    # value_weight x squad cost (~75), so every move failed min_total_gain and the run always held.
    src, names = _gate_pool(tmp_path)
    res = og.optimise_transfers_multi(src, names, max_transfers=1, num_fixtures=2, fixture_weights=[1.0, 0.8],
                                      bench_slot_weights=(0.25, 0.05, 0.01), gk_bench_weights=[0.05, 0.05],
                                      num_solutions=1, value_weight=value_weight,
                                      min_f1_gain=0.1, min_total_gain=1.0, min_remaining_gain=1.0)
    sols, _ = res
    assert list(sols[0]["transfers_in"]["Player Name"]) == ["X"]


def test_market_copy_survives_sell_price_edit():
    df = pd.DataFrame({"Cost": [6.2, 5.0]})
    market = pd.to_numeric(df["Cost"], errors="coerce").copy()
    df.loc[0, "Cost"] = 5.9
    assert market.iloc[0] == 6.2


def test_resolve_squad_names_accents_unique_substring_and_failures():
    master = ["Amad Muharemović", "Gabriel", "Gabriel Jesus", "Gabriel Martinelli", "Bukayo Saka"]
    assert og.resolve_squad_names(master, ["Amad Muharemovic", "Saka", "Gabriel"]) == \
        ["Amad Muharemović", "Bukayo Saka", "Gabriel"]          # folded exact, unique substring, exact
    with pytest.raises(SystemExit, match="ambiguous"):
        og.resolve_squad_names(master, ["Gabr"])
    with pytest.raises(SystemExit, match="not in the players master"):
        og.resolve_squad_names(master, ["Nobody"])


def test_bench_line_says_who_a_nailed_bench_player_would_replace(capsys):
    df = _squad_df()                                  # bench = GK B + D5, F2, F3 (D4 is the 11th starter at 0.9)
    df["Team"], df["Cost"], df["F1 Start"] = "T", 5.0, 1.0
    df.loc[df["Player Name"] == "D5", ["F1 XP", "F1 Start"]] = [0.85, 0.5]   # 1.70 if he starts > D4's 0.9
    df.loc[df["Player Name"] == "F2", ["F1 XP", "F1 Start"]] = [0.5, 0.9]    # 0.56 if he starts: still bench
    xi, bench, cap = og.pure_xp_lineup(list(df.index), df, "F1 XP", vice_cover=False)
    sol = {"fixtures": ["F1"], "starting_lineups": {"F1": xi}, "captains": {"F1": cap},
           "bench_players": {"F1": bench}, "final_squad": df}
    og.display_starting_lineup_from_solution(sol)
    out = capsys.readouterr().out
    d5 = next(l for l in out.splitlines() if " D5 " in l)
    f2 = next(l for l in out.splitlines() if " F2 " in l)
    assert "at 100% he STARTS, replacing D4 (0.90)" in d5
    assert "stays on bench even at 100%" in f2
