"""2026-12-16 optimiser changes: HOLD row vice cover, dominance pruning, gate-end message."""
import pandas as pd
import pytest

pulp = pytest.importorskip("pulp")  # optimisers run under the PuLP venv (env/Scripts/python)

import optimisation as og
from tests.test_vice_captain_cover import _doubtful_m1


def test_hold_horizon_xi_includes_vice_cover_and_matches_baseline():
    df = _doubtful_m1()
    _, _, _, f1_xi = og.calculate_optimised_baseline(df, list(df.index), ["F1"], [1.0], (0.3, 0.1, 0.05), [0.1])
    hold = og.build_hold_pseudo_solution(df, list(df.index), ["F1"], 0.0)
    assert og.horizon_bands(hold, df)[0][1] == pytest.approx(f1_xi)      # 42.1 + 5.575, cover included


def _pool(n_clubs=12, own_team=None):
    """A MID p (row 0) beaten by one cheaper, better MID at each of n_clubs clubs; 50 filler GK
    keep p and the dominators out of the top-40 cover candidates."""
    rows = [("p", "MID", "Z", 5.0, 2.0, 2.0)]
    rows += [(f"q{k}", "MID", f"C{k}", 5.0, 2.5, 2.5) for k in range(n_clubs)]
    rows += [(f"g{k}", "GK", f"G{k}", 4.0, 9.0, 9.0) for k in range(50)]
    df = pd.DataFrame(rows, columns=["Player Name", "Position", "Team", "Cost", "F1 XP", "F2 XP"])
    df["F1 Start"] = df["F2 Start"] = 1.0
    return df


def test_dominated_player_is_pruned_only_with_enough_clubs():
    assert 0 in og.find_dominated(_pool(10), ["F1", "F2"]).index          # 10 >= 5 slots + 5 full clubs
    assert 0 not in og.find_dominated(_pool(9), ["F1", "F2"]).index       # one short: kept
    assert 0 not in og.find_dominated(_pool(10), ["F1", "F2"], num_solutions=2).index   # alternatives guard


def test_owned_and_cover_candidates_are_never_pruned():
    assert 0 not in og.find_dominated(_pool(12), ["F1", "F2"], keep_idx={0}).index
    df = _pool(12).iloc[:13]                                              # no GK filler: p is top-40 by XP
    assert len(og.find_dominated(df, ["F1", "F2"])) == 0


def test_identical_players_never_knock_each_other_out():
    df = _pool(0)
    df = pd.concat([df] + [df.iloc[[0]].assign(**{"Player Name": f"p{k}", "Team": f"T{k}"}) for k in range(12)],
                   ignore_index=True)
    pruned = og.find_dominated(df, ["F1", "F2"])
    mids = df.index[df["Position"] == "MID"]
    assert len(set(mids) - set(pruned.index)) >= 1                        # tie-break keeps the first copies
    kept_mids = set(df.loc[list(set(mids) - set(pruned.index)), "Player Name"])
    assert set(pruned.loc[pruned.index.isin(mids), "Example dominator"]) <= kept_mids
