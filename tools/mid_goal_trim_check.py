"""Is the midfielder goal trim (config.MID_GOAL_TRIM) still right? Read-only; run every ~5 gameweeks.

1. The gap: for starters priced under 4.0, real xG and goals as a share of what their odds predict (today's curve,
   before any trim), midfielders beside forwards, per season and for the latest gameweeks. Ranges resample players.
2. The size: cuts of 0-20% on the live ramp, scored on who scored, squared xG error (midfield starters) and squared
   points error (every midfielder with a start chance, and starters only). Points use this season only: 2025-26's
   archived XP was built on uncorrected chances. Archived XP already holds the trim from TRIM_FROM, so it is
   taken back out before each cut is tried.

How to read it:
  keep 10%     midfielders' xG share stays clearly under 1 and 10% still beats 0%
  go to 15%+   it beats 10% on all measures, this season included
  halve / off  this season's xG share climbs to ~0.95, or 0% wins on scorers and xG
  forwards     only act if their share leaves 1 on both seasons together

    env/Scripts/python tools/mid_goal_trim_check.py [--max-odds 4.0] [--recent 5]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fpl_pipeline import config, history, model, odds_history  # noqa: E402

TRIM_FROM = ("2026-2027", 16)          # first gameweek whose archived XP includes the trim
LIVE = (0.10, 0.12, 0.22)              # the setting archived since then - update both if it is ever changed
CUTS = (0.0, 0.05, 0.10, 0.15, 0.20)
DRAWS = 2000


def actuals(weeks):
    """Played weeks only: a gameweek counts once every one of its matches has finished player rows."""
    base, parts = os.path.dirname(config.FPL_DATA_DIR), []
    for season, gw in weeks:
        f = os.path.join(base, season, "By Gameweek", f"GW{int(gw)}", "player_gameweek_stats.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            if d["starts"].sum() >= 18 * 11:          # at least nine full matches in
                parts.append(d[["id", "starts", "goals_scored", "expected_goals", "event_points"]]
                             .drop_duplicates("id").assign(Season=season, Gameweek=gw))
    return pd.concat(parts).rename(columns={"id": "player_id", "goals_scored": "goals", "expected_goals": "xg",
                                            "event_points": "pts"})


def load():
    o = pd.read_csv(odds_history.OUT, low_memory=False)
    o = o[(o["market"] == "Score 1+") & o["raw_odds"].notna() & o["Position"].isin(["MID", "FWD"])]
    h = pd.read_csv(history.PLAYER_HISTORY_CSV, low_memory=False,
                    usecols=["Season", "Gameweek", "player_id", "F1 Start", "F1 XP"])
    key = ["Season", "Gameweek", "player_id"]
    x = o.merge(h.drop_duplicates(key), on=key)
    x = x.merge(actuals(x[key[:2]].drop_duplicates().values), on=key)
    p = x["corrected_chance"]
    x["pred"] = p + model.brace_score2(p) + model.poisson_score3(p)
    mid = x["Position"] == "MID"
    live = (x["Season"] == TRIM_FROM[0]) & (x["Gameweek"] >= TRIM_FROM[1]) & mid
    x["xp0"] = x["F1 XP"] + np.where(live, x["F1 Start"] * 5 * x["pred"] * LIVE[0] * ramp(p), 0.0)
    return x


def ramp(p):
    return np.clip((p - LIVE[1]) / (LIVE[2] - LIVE[1]), 0, 1)


def share(x, col, rng):
    g = x.groupby(["Season", "player_id"])[[col, "pred"]].sum().to_numpy()
    v = g[rng.integers(0, len(g), (DRAWS, len(g)))].sum(1)
    lo, hi = np.percentile(v[:, 0] / v[:, 1], [5, 95])
    return f"{x[col].sum() / x['pred'].sum():.2f} ({lo:.2f}-{hi:.2f})"


def sure(x, gain, rng):
    """Share of player resamples in which the gain is positive."""
    g = pd.DataFrame({"s": x["Season"], "i": x["player_id"], "v": gain}).groupby(["s", "i"])["v"].sum().to_numpy()
    return (g[rng.integers(0, len(g), (DRAWS, len(g)))].sum(1) > 0).mean()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-odds", type=float, default=4.0)
    ap.add_argument("--recent", type=int, default=5, help="latest gameweeks shown on their own")
    a = ap.parse_args(argv)
    rng, x = np.random.default_rng(7), load()
    now = x[x["Season"] == config.SEASON]
    last = int(now["Gameweek"].max())
    print(f"live setting {config.MID_GOAL_TRIM}; results to GW{last}\n\n1. Starters under {a.max_odds}: real / predicted")
    s = x[(x["starts"] > 0) & (x["raw_odds"] < a.max_odds)]
    groups = [(sn, s[s["Season"] == sn]) for sn in sorted(s["Season"].unique())]
    groups += [("all weeks", s), (f"GW{last - a.recent + 1}-{last}",
                                  s[(s["Season"] == config.SEASON) & (s["Gameweek"] > last - a.recent)])]
    for name, g in groups:
        for pos in ("MID", "FWD"):
            q = g[g["Position"] == pos]
            print(f"  {name:<10} {pos}  starts {len(q):>4}   xG {share(q, 'xg', rng)}   goals {share(q, 'goals', rng)}")

    print("\n2. Cut size (gain over no cut; 'sure' = how often it holds up when players are resampled)")
    mid = x[x["Position"] == "MID"]
    for sn in sorted(x["Season"].unique()):
        d = mid[(mid["Season"] == sn) & (mid["starts"] > 0)]
        w = mid[(mid["Season"] == sn) & (mid["F1 Start"] > 0)]
        hit, p0 = (d["goals"] > 0).astype(float), d["corrected_chance"]
        loss = lambda p: -(hit * np.log(p) + (1 - hit) * np.log(1 - p))          # noqa: E731
        for cut in CUTS[1:]:
            k = 1 - cut * ramp(p0)
            scorer = loss(p0) - loss(p0 * k)
            xg = (d["xg"] - d["pred"]) ** 2 - (d["xg"] - d["pred"] * k) ** 2
            text = (f"  {sn} {cut:>4.0%}  scorers {scorer.mean() * 1e3:+.2f} (sure {sure(d, scorer, rng):.0%})   "
                    f"xG error {-xg.sum() / ((d['xg'] - d['pred']) ** 2).sum():+.1%} (sure {sure(d, xg, rng):.0%})")
            if sn not in ("2025-2026",):
                for label, q in (("points, all", w), ("starters", w[w["starts"] > 0])):
                    off = q["F1 Start"] * 5 * q["pred"] * cut * ramp(q["corrected_chance"])
                    gain = (q["pts"] - q["xp0"]) ** 2 - (q["pts"] - q["xp0"] + off) ** 2
                    text += f"   {label} {gain.mean():+.3f} (sure {sure(q, gain, rng):.0%})"
            print(text)


if __name__ == "__main__":
    main()
