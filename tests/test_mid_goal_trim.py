import pandas as pd

from fpl_pipeline import config, model


def test_only_midfielders_are_trimmed_and_it_eases_in(monkeypatch):
    monkeypatch.setattr(config, "MID_GOAL_TRIM", (0.10, 0.12, 0.22))
    pos = pd.Series(["MID", "MID", "MID", "MID", "FWD", "DEF", "GK", "MID"])
    p = pd.Series([0.10, 0.17, 0.22, 0.45, 0.45, 0.30, 0.0, None])
    assert [round(x, 4) for x in model.mid_goal_trim(pos, p)] == [1.0, 0.95, 0.90, 0.90, 1.0, 1.0, 1.0, 1.0]


def test_higher_chance_never_means_fewer_goal_points():
    p = pd.Series([i / 1000 for i in range(1, 900)])
    goals = p * model.mid_goal_trim(pd.Series(["MID"] * len(p)), p)
    assert goals.is_monotonic_increasing


def test_off_switch(monkeypatch):
    monkeypatch.setattr(config, "MID_GOAL_TRIM", None)
    assert (model.mid_goal_trim(pd.Series(["MID"]), pd.Series([0.4])) == 1.0).all()
