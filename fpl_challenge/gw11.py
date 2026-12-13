"""GW11 'Make the Call' — players who come on as a SUBSTITUTE earn TRIPLE points. One per club.

Our projections only count starts, so the sub route is added on top:

    P(sub on) = available × (1 − start chance) × sub-on rate when not starting
    sub pts   = 1 (appearance) + goal+assist points per start × sub minutes ÷ START_MINS
    extra     = 3 × P(sub on) × sub pts

Sub pts come from THIS WEEK's goal/assist odds (the same per-start goal and assist chances as our
normal projection), scaled down to his usual cameo length. Clean sheets, DefCon and bonus are
left out — a 20-30 minute cameo rarely earns them (no clean sheet under 60 minutes).

Sub-on rate and cameo minutes come from FPL's per-gameweek data (build_subs.py): this season plus
last season at half weight, steadied toward the position average so a couple of cameos can't
dominate. The sub-on rate only counts weeks he was AVAILABLE (injured weeks aren't 'didn't come
on'). A player CONFIRMED on the bench is steadied toward the bench rate instead (subs used per
team-match ÷ 8 outfield seats, by position) — being on the bench is a much better sign than just
'didn't start'. 'available' this week is FPL's status flag (injured / suspended -> 0, doubtful ->
its chance).

Late swaps: list players confirmed ON THE BENCH in confirmed_bench — they stay in the pool with a
0% start chance (exactly the players this week rewards). confirmed_not_starting still means not in
the matchday squad at all (removed). 'Bring in if they start' values a starter at his full-start
XP (no sub route); 'if a pick doesn't start' keeps him at his off-the-bench value when that still wins.
"""
import argparse
import glob
import os

import pandas as pd

import challenge_core as cc

SUBS_CSV = os.path.join(cc.INPUTS, "fpl_challenge_subs.csv")
CORE = os.path.join(cc.ROOT, "fpl_data", "FPL-Core-Insights", "data", "2026-2027", "By Gameweek")
SEASON, LAST_WEIGHT = "2026-2027", 0.5
PRIOR_N_RATE = 4.0      # pseudo non-starts at the prior sub-on rate
PRIOR_N_MINS = 3.0      # pseudo sub appearances at the position's cameo length
START_MINS = 80.0       # minutes a starter's per-start goal/assist chances cover
SUB_MULT = 3.0


def availability():
    """player_id -> chance he is available this week, from FPL's latest status flag."""
    files = []
    for f in glob.glob(os.path.join(CORE, "GW*", "playerstats.csv")):
        try:
            gw = int(os.path.basename(os.path.dirname(f))[2:])
        except ValueError:
            continue
        files.append((gw, f))
    for gw, f in sorted(files, reverse=True):
        ps = pd.read_csv(f)
        if "status" not in ps.columns or ps["status"].isna().all():
            continue
        out = {}
        for _, r in ps.iterrows():
            st, ch = r.get("status"), r.get("chance_of_playing_next_round")
            if st == "a":
                out[r["id"]] = 1.0
            elif st == "d":
                out[r["id"]] = (float(ch) / 100.0) if pd.notna(ch) else 0.5
            else:                                   # injured / suspended / unavailable / not in league
                out[r["id"]] = 0.0
        return out
    return {}


def sub_profile(df, bench_mask):
    """Per-player (sub-on rate when not starting, cameo minutes, historical pts per cameo)."""
    s = pd.read_csv(SUBS_CSV)
    pri = s[s["player_id"] == -1].set_index("position")
    s = s[s["player_id"] != -1].copy()
    s["w"] = s["season"].map(lambda x: 1.0 if x == SEASON else LAST_WEIGHT)
    s["ns_w"] = s["avail_ns"] * s["w"]
    s["apps_w"], s["mins_w"], s["pts_w"] = s["sub_apps"] * s["w"], s["sub_mins"] * s["w"], s["sub_pts"] * s["w"]
    agg = s.groupby("player_id")[["ns_w", "apps_w", "mins_w", "pts_w"]].sum()

    outfield = pri.loc[[p for p in ("DEF", "MID", "FWD") if p in pri.index]]
    of_rate = outfield["sub_apps"].sum() / max(outfield["avail_ns"].sum(), 1)
    bench_rate = (pri.loc["BENCH", "sub_apps"] / max(pri.loc["BENCH", "avail_ns"], 1)
                  if "BENCH" in pri.index else 0.52)

    rate, mins, hist = [], [], []
    for i in df.index:
        pos = df.loc[i, "Position"]
        pr = pri.loc[pos] if pos in pri.index else None
        p_rate = (pr["sub_apps"] / max(pr["avail_ns"], 1)) if pr is not None else 0.4
        if bench_mask[i]:            # on the bench: the bench rate, keeping the position's tilt
            p_rate = min(0.95, bench_rate * p_rate / of_rate) if pos != "GK" else 0.0
        p_mins = (pr["sub_mins"] / max(pr["sub_apps"], 1)) if pr is not None else 22.0
        a = agg.loc[df.loc[i, "player_id"]] if df.loc[i, "player_id"] in agg.index else None
        ns, apps, m, pts = (a["ns_w"], a["apps_w"], a["mins_w"], a["pts_w"]) if a is not None else (0, 0, 0, 0)
        rate.append(min(1.0, (apps + PRIOR_N_RATE * p_rate) / (ns + PRIOR_N_RATE)))
        mins.append((m + PRIOR_N_MINS * p_mins) / (apps + PRIOR_N_MINS))
        hist.append(pts / apps if apps > 0 else float("nan"))
    return pd.Series(rate, df.index), pd.Series(mins, df.index), pd.Series(hist, df.index)


def attack_per_start(df):
    """Goal + assist points for a full start this week (not scaled by start chance)."""
    g = lambda c: cc._series(df, c)
    goals = df["Position"].map(cc.GOAL_POINTS).astype(float) * (g("F1 Score 1+") + g("F1 Score 2+") + g("F1 Score 3+"))
    return goals + 3.0 * (g("F1 Assist") + g("F1 Assist 2+"))


def compute(df, confirmed_bench=()):
    """Adds p_sub, sub_rate, sub_mins, pts_per_sub, eff_xp, cap_bonus, boosted, if_start, if_bench."""
    bench, missed = cc.match_names(df, list(confirmed_bench))
    if missed:
        cc._big_warning([f"confirmed_bench: NO MATCH for {', '.join(missed)} — not applied."])
    avail = df["player_id"].map(availability()).fillna(1.0)
    m = df["Player Name"].isin(bench)
    # value IF HE STARTS, taken before a bench confirmation zeroes his start
    if_start = (df[cc.XP_COL] * cc.start_ratio(df)).where(df["F1 Start"].fillna(0) > 0, 0.0)
    if m.any():
        df.loc[m, "F1 Start"] = 0.0            # on the bench: no starting points...
        df.loc[m, cc.XP_COL] = 0.0
        avail[m] = 1.0                         # ...but definitely in the squad
        print(f"  confirmed on the BENCH: {', '.join(sorted(bench))}")
    rate, mins, hist = sub_profile(df, m)
    ppa = 1.0 + attack_per_start(df) * mins / START_MINS
    start = df["F1 Start"].fillna(0.0)
    df["sub_rate"], df["sub_mins"], df["pts_per_sub"], df["hist_pts_per_sub"] = rate, mins, ppa, hist
    df["p_sub"] = avail * (1.0 - start) * rate
    extra = SUB_MULT * df["p_sub"] * ppa
    df["eff_xp"] = df[cc.XP_COL] + extra
    df["cap_bonus"] = df["eff_xp"]
    df["boosted"] = extra > 0.5
    # late-swap values: IF HE STARTS he can't come off the bench -> full-start XP only;
    # IF HE'S BENCHED (in the squad) -> sub route only, at the bench sub-on rate
    df["if_start"] = if_start
    bench_rate, _, _ = sub_profile(df, pd.Series(True, index=df.index))
    df["if_bench"] = SUB_MULT * bench_rate * ppa
    return df


def main(confirmed_not_starting=None, confirmed_starting=None, confirmed_bench=None,
         current_team=None, captain=None, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-club", type=int, default=1)
    args = ap.parse_args()

    df = cc.load_players(gw=11)   # snapshots/gw11.csv if it exists, else the live master
    df = cc.confirm_not_starting(df, list(confirmed_not_starting or []))   # not in the squad
    df = cc.confirm_starting(df, list(confirmed_starting or []))
    cc.set_live(df, current_team, captain, now)
    df = compute(df, confirmed_bench or [])

    title = ["FPL CHALLENGE  |  GW11 'Make the Call'  |  substitutes score TRIPLE",
             "extra = 3 × P(comes on) × (1 + goal/assist pts per start × cameo mins ÷ 80)"]
    # watchlist values a starter at his full-start XP (no sub route); the contingency keeps a
    # benched pick at his off-the-bench value (if he's out of the squad entirely, just swap him)
    cc.solve_and_report(df, args.max_per_club, title, "SUB x3",
                        cond_eff=df["if_start"], cond_cap=df["if_start"], if_out_eff=df["if_bench"])


if __name__ == "__main__":
    # confirmed_bench: named on the bench (the players this week rewards) — kept, start set to 0.
    # confirmed_not_starting: not in the matchday squad — removed. confirmed_starting: in the XI.
    # current_team / captain: once matches start, your six and captain for live locking.
    main(confirmed_not_starting=[], confirmed_starting=[],
         confirmed_bench=['Rayan Cherki', 'Josko Gvardiol', 'Gonzalo Garcia'],
         current_team=[], captain=None)
