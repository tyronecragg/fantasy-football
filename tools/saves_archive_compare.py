"""Served vs history-trained saves chances (2026-12-14). Run tools/saves_history_test.py first.
Compares the 3+/6+ saves chance the pipeline actually SERVED (archive F1, and F2 from the week before) with model D
(logistic: win, opp, home, market goals for/against, as-of shots-on-target rates; trained on all earlier seasons back to
2016-17) on the same keeper-matches. Caveat: D uses closing odds, the served numbers used pre-deadline prices.
"""
import os, sys
import numpy as np, pandas as pd
ROOT = r"C:\Users\Tyrone\Documents\FPL"; os.chdir(ROOT); sys.path.insert(0, ROOT)
from fpl_pipeline import names  # noqa

D = pd.read_csv(os.path.join(ROOT, "fpl_data", "research", "saves_history_rows.csv"))
D = D[D.season.isin(["2025-26", "2026-27"])]
A = pd.read_csv("inputs/historical_player_data.csv", low_memory=False)
A = A[A.Position == "GK"].copy()
A["season"] = A.Season.str[:5] + A.Season.str[7:]
for c in ["F1 Start", "F1 3+ Saves", "F1 6+ Saves", "F2 3+ Saves", "F2 6+ Saves", "Gameweek"]:
    A[c] = pd.to_numeric(A[c], errors="coerce")
A["Team"] = names.apply_team_names(A.Team)
A = A.sort_values("F1 Start").drop_duplicates(["season", "Gameweek", "Team"], keep="last")       # likely starter's row
f1 = A.assign(opp=names.apply_team_names(A["F1 Opponent"]), home=(A["F1 Venue"] == "H").astype(float))
f1 = f1[["season", "Gameweek", "Team", "opp", "home", "F1 3+ Saves", "F1 6+ Saves"]]
# F2 served the week before, keyed to that fixture
f2 = A.assign(Gameweek=A.Gameweek + 1)[["season", "Gameweek", "Team", "F2 3+ Saves", "F2 6+ Saves"]]
S = f1.merge(f2, on=["season", "Gameweek", "Team"], how="left").rename(columns={"Team": "team"})
M = S.merge(D, on=["season", "team", "opp", "home"], how="inner")
print(f"matched keeper-matches: {len(M)} (" + ", ".join(f"{s} {n}" for s, n in M.season.value_counts().sort_index().items()) + ")")
rng = np.random.default_rng(0)
for thr in (3, 6):
    y = (M.saves >= thr).astype(float)
    print(f"\n== {thr}+ saves ==")
    for served in (f"F1 {thr}+ Saves", f"F2 {thr}+ Saves"):
        m = M[served].notna()
        e, yy = M[m], y[m]
        base = (e[served] - yy) ** 2
        for lab, c in [("served", served), ("history model D", f"D_saves{thr}")]:
            br = (e[c] - yy) ** 2
            d = (br - base).groupby(e.season + e.team).sum(); u = d.index.values
            bs = [d.reindex(rng.choice(u, len(u))).sum() for _ in range(1000)]
            print(f"  vs {served[:2]} served  n={m.sum():4d}  {lab:16s} pred/actual {e[c].mean() / yy.mean():.2f}  brier {br.mean():.4f}  "
                  f"P(better than served) {np.mean(np.array(bs) < 0):.2f}")
