import pandas as pd
import pytest

pulp = pytest.importorskip("pulp")  # optimisers run under the PuLP venv (env/Scripts/python)

import optimisation as og
from tests.test_optimiser_bench_slots import _squad_df


def _two_week_pool():
    """The 15-man squad plus one outside forward, X: useless in F1 (would sit on the bench), huge in F2."""
    df = _squad_df()
    df["F2 XP"] = df["F1 XP"]
    df = pd.concat([df, pd.DataFrame({"Player Name": ["X"], "Position": ["FWD"],
                                      "F1 XP": [0.1], "F2 XP": [10.0]})], ignore_index=True)
    df["Team"] = [f"T{i}" for i in range(len(df))]
    df["Cost"] = 5.0
    df["_obj0"] = df["F1 XP"] + 0.8 * df["F2 XP"]   # the planner's flat pre-filter column for step 0
    return df


def _best(df, gate):
    w, slots, gk = [1.0, 0.8], [(0.25, 0.05, 0.01)] * 2, [0.05] * 2
    return og._tc_best_squad_rich(df, 75.0, ["F1 XP", "F2 XP"], w, 0, list(range(15)), 1, slots, gk, gate=gate)


def test_ungated_plan_buys_a_player_who_only_helps_later():
    sq = _best(_two_week_pool(), None)
    assert 15 in sq and 14 not in sq            # X in for F3 (0.4), the weakest forward


def test_gate_blocks_a_signing_who_would_sit_on_the_bench_this_week():
    # X adds nothing to the F1 XI (he'd be benched), so a +0.1 F1 gate refuses the move
    assert _best(_two_week_pool(), (0.1, 0.0, 0.0)) is None


def test_gate_allows_the_move_once_only_later_weeks_are_gated():
    sq = _best(_two_week_pool(), (0.0, 1.0, 1.0))  # tail and total gains are large
    assert 15 in sq


def test_exclude_returns_the_next_best_distinct_squad():
    df = _two_week_pool()
    w, slots, gk = [1.0, 0.8], [(0.25, 0.05, 0.01)] * 2, [0.05] * 2
    best = og._tc_best_squad_rich(df, 75.0, ["F1 XP", "F2 XP"], w, 0, list(range(15)), 1, slots, gk)
    alt = og._tc_best_squad_rich(df, 75.0, ["F1 XP", "F2 XP"], w, 0, list(range(15)), 1, slots, gk,
                                 exclude=[frozenset(best)])
    assert alt is not None and set(alt) != set(best)
    assert len(set(alt) - set(range(15))) <= 1   # still within the 1-transfer limit


def test_top_plans_dedupes_identical_moves_and_ranks_by_value():
    mv = lambda o, i: (1, ([o], [i]))
    leaves = [{"wtotal": 10.0, "plan": [mv("A", "B"), (0, ([], []))]},
              {"wtotal": 9.9, "plan": [mv("A", "B"), (0, ([], []))]},   # same moves -> dropped
              {"wtotal": 9.5, "plan": [(0, ([], [])), mv("A", "B")]},   # same players, later GW -> distinct
              {"wtotal": 9.0, "plan": [mv("C", "D"), (0, ([], []))]}]
    top = og._top_plans(leaves, 3)
    assert [r["wtotal"] for r in top] == [10.0, 9.5, 9.0]


def test_force_out_and_force_in_bind_the_planner():
    df = _two_week_pool()
    w, slots, gk = [1.0, 0.8], [(0.25, 0.05, 0.01)] * 2, [0.05] * 2
    args = (df, 75.0, ["F1 XP", "F2 XP"], w, 0, list(range(15)), 1, slots, gk)
    assert 15 in og._tc_best_squad_rich(*args)                      # X is the natural buy...
    sq = og._tc_best_squad_rich(*args, force_out=[15])
    assert sq is None or 15 not in sq                                # ...but never when excluded
    sq = og._tc_best_squad_rich(*args, force_in=[15], force_out=[14])
    assert 15 in sq and 14 not in sq



def _churn_leaves(tmp_path, monkeypatch, gap):
    # M1 blanks F1 then is great; outsider Y is great in F1 only. The old planner sold M1 for Y now and
    # swapped back next GW (2026-12-11: Rogers out, Mbeumo kept one week, then Rogers bought back).
    df = _squad_df()
    df["F2 XP"] = df["F1 XP"]
    df["F3 XP"] = df["F1 XP"]
    df.loc[df["Player Name"] == "M1", ["F1 XP", "F2 XP", "F3 XP"]] = [0.0, 6.0, 6.0]
    df = pd.concat([df, pd.DataFrame({"Player Name": ["Y"], "Position": ["MID"],
                                      "F1 XP": [8.0], "F2 XP": [0.0], "F3 XP": [0.0]})], ignore_index=True)
    df["Team"] = [f"T{i}" for i in range(len(df))]
    df["Cost"] = 5.0
    (tmp_path / "outputs").mkdir()
    src = tmp_path / "outputs" / "m.csv"
    df.to_csv(src, index=False)
    got = {}
    monkeypatch.setattr(og, "_print_top_plans", lambda leaves, *a: got.setdefault("leaves", leaves))
    og.transfer_timing_check(str(src), list(df["Player Name"][:15]), lookahead_gws=3, free_transfers=2,
                             max_per_gw=1, num_fixtures=3, ownership_weights=[1, 1, 1],
                             reliability_weights=[1, 1, 1], lookahead_solutions=3, min_rebuy_gap=gap)
    return got["leaves"]


def _churns(plan):
    sold, bought = set(), set()
    for _, (out, inn) in plan:
        if set(inn) & sold or set(out) & bought:
            return True
        sold |= set(out)
        bought |= set(inn)
    return False


def test_plan_never_buys_back_or_resells_inside_the_gap(tmp_path, monkeypatch):
    leaves = _churn_leaves(tmp_path, monkeypatch, gap=4)
    assert leaves and not any(_churns(leaf["plan"]) for leaf in leaves)
    best = max(leaves, key=lambda r: r["wtotal"])
    assert "M1" not in best["plan"][0][1][0]        # the swap is barred, so it keeps M1 - not "sell and never return"


def test_gap_of_one_allows_the_quick_swap_back(tmp_path, monkeypatch):
    leaves = _churn_leaves(tmp_path, monkeypatch, gap=1)
    assert _churns(max(leaves, key=lambda r: r["wtotal"])["plan"])
