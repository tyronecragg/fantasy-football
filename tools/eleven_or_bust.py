"""EPL '11 or Bust' — pick a team; first to EXACTLY 11 goals (counted from the race's first gameweek)
at the end of any gameweek wins. A match that would take a team past 11 is a bust:
  default        the team goes back to its total from before that match
  --bust-to-zero the team goes back to 0

Ranks every team by its chance of winning, simulating the race many times from this week's fixtures.
Each team's expected goals per fixture come from the master's clean-sheet chances
(goals vs an opponent = -ln(opponent clean-sheet chance)), F1..F17. Gameweeks tied on 11 split the win.

    env/Scripts/python tools/eleven_or_bust.py                     # race starts at the master's F1
    env/Scripts/python tools/eleven_or_bust.py --bust-to-zero
    env/Scripts/python tools/eleven_or_bust.py --totals "Arsenal=4,Liverpool=6"   # mid-race totals
    env/Scripts/python tools/eleven_or_bust.py --backtest          # replay past seasons' races
"""
import argparse
import collections
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER = os.path.join(ROOT, "outputs", "players_master.csv")
TARGET = 11


def step(tot, goals, to_zero):
    x = tot + goals
    return np.where(x <= TARGET, x, 0 if to_zero else tot)


def expected_goals():
    m = pd.read_csv(MASTER, low_memory=False)
    m.columns = m.columns.str.strip()
    ks = [k for k in range(1, 18) if f"F{k} Clean Sheet" in m.columns and f"F{k} Opponent" in m.columns]
    teams = sorted(m["Team"].dropna().unique())
    lam = np.zeros((len(teams), len(ks)))
    for j, k in enumerate(ks):
        g = m.groupby("Team").agg(cs=(f"F{k} Clean Sheet", "median"), opp=(f"F{k} Opponent", "first"))
        for i, t in enumerate(teams):
            o = g.loc[t, "opp"] if t in g.index else None
            if isinstance(o, str) and o in g.index and pd.notna(g.loc[o, "cs"]):
                lam[i, j] = -np.log(np.clip(g.loc[o, "cs"], 0.02, 0.95))   # blank week -> 0
    return teams, lam


def simulate(teams, lam, to_zero, start_totals=None, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    tot = np.tile(np.array([start_totals.get(t, 0) for t in teams] if start_totals else [0] * len(teams)),
                  (n, 1))
    alive = np.ones(n, bool)
    share = np.zeros(len(teams))
    win_gw = np.full(n, -1)
    for j in range(lam.shape[1]):
        tot = step(tot, rng.poisson(lam[:, j], tot.shape), to_zero)
        hit = (tot == TARGET) & alive[:, None]
        f = hit.any(1)
        share += (hit[f] / hit[f].sum(1, keepdims=True)).sum(0)
        win_gw[f] = j
        alive &= ~f
    return share / n, win_gw, alive.mean()


def backtest(to_zero):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "fpl_data", "football_data", "E0_*.csv")))[:-1]:
        d = pd.read_csv(f)
        d["Date"] = pd.to_datetime(d["Date"], dayfirst=True)
        seq = collections.defaultdict(list)
        for _, r in d.sort_values("Date").iterrows():
            seq[r.HomeTeam].append(r.FTHG)
            seq[r.AwayTeam].append(r.FTAG)
        gpg = {t: np.mean(v) for t, v in seq.items()}
        rank = {t: i + 1 for i, t in enumerate(sorted(gpg, key=gpg.get, reverse=True))}
        teams = list(seq)
        for s in range(0, 30, 2):
            tot = np.zeros(len(teams), int)
            for g in range(s, min(len(v) for v in seq.values())):
                tot = step(tot, np.array([seq[t][g] for t in teams]), to_zero)
                if (tot == TARGET).any():
                    w = [teams[i] for i in np.flatnonzero(tot == TARGET)]
                    rows += [dict(rank=rank[t], length=g - s + 1, share=1 / len(w)) for t in w]
                    break
    r = pd.DataFrame(rows)
    races = r["share"].sum()
    bands = pd.cut(r["rank"], [0, 1, 3, 7, 20], labels=["1st", "2nd-3rd", "4th-7th", "8th+"])
    print(f"BACKTEST ({'bust -> 0' if to_zero else 'bust -> pre-match total'}): {races:.0f} races, "
          f"median length {r['length'].median():.0f} GWs (range {r['length'].min()}-{r['length'].max()})")
    print("wins by season scoring rank:")
    print((r.groupby(bands, observed=False)["share"].sum() / races * 100).round(0).astype(int)
          .astype(str).add("%").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bust-to-zero", action="store_true")
    ap.add_argument("--totals", default="", help='current race totals, e.g. "Arsenal=4,Liverpool=6"')
    ap.add_argument("--backtest", action="store_true")
    a = ap.parse_args()
    if a.backtest:
        backtest(a.bust_to_zero)
        return
    totals = {k.strip(): int(v) for k, v in (p.split("=") for p in a.totals.split(",") if p.strip())}
    teams, lam = expected_goals()
    win, gw, unresolved = simulate(teams, lam, a.bust_to_zero, totals)
    out = pd.DataFrame({"team": teams, "win %": 100 * win, "exp goals next 5": lam[:, :5].sum(1)})
    out = out.sort_values("win %", ascending=False).reset_index(drop=True)
    out.index += 1
    print(f"11 OR BUST ({'bust -> 0' if a.bust_to_zero else 'bust -> pre-match total'}), "
          f"race from the master's F1; typical length {np.median(gw[gw >= 0]) + 1:.0f} GWs")
    print(out.round(1).to_string())
    if unresolved > 0.001:
        print(f"no winner within {lam.shape[1]} GWs in {unresolved:.1%} of runs")


if __name__ == "__main__":
    main()
