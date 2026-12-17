"""Start-probability tooling for inputs/starting_lineups.csv (2026-12-16).

    python tools/lineups.py check                 # sanity-check the raw file (run after every edit / roll)
    python tools/lineups.py apply SETS.py         # preview a sweep's edits (diff only)
    python tools/lineups.py apply SETS.py --apply # write them (backup to outputs/lineup_backups/)

check (exit code 1 on any hard failure):
  HARD  every team's F1 sums to 11 (+-0.005); F2-F8 each within [11, 11.05]; values in 0..1, no blanks,
        no duplicate rows; F1 never above FPL's availability flag (zero tolerance).
  WARN  stuck rows for a human to judge: F1 >= .30 but F2-F8 all < .05 (an F1-only edit that will be
        lost at the next roll), and players who started 2+ of the last 3 gameweeks but have F1 and F2
        below .10 (some are genuine injuries / sales - check the flag column).

apply: SETS.py defines S = {team: {player: value}}. value is
    x            F1 = x. If the player's F2-F8 are all ~0 and x >= .30 the value is carried to F2-F8 too
                 (printed) - the 2026-12-15 Harwood-Bellis bug, where an F1-only raise from 0 was lost
                 at the rollover.
    r(a, b)      F1 = a, F2-F8 = b           (import it: `from tools.lineups import r`, or define it)
    [a, b, c..]  F1..Fk explicitly; later columns untouched
F1 is capped at the FPL flag. Then each team is rebalanced - F1 to exactly 11, F2-F8 into [11, 11.05] - by
rescaling only players NOT set in this sweep with 0 < value < 1 (trims hit backups <= .5 first; flagged
players are never pushed up in F1). Ends by running check.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import unicodedata
import urllib.request
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpl_pipeline import config, ingest, names  # noqa: E402

LINEUPS = os.path.join(config.INPUTS_DIR, "starting_lineups.csv")
BACKUP_DIR = os.path.join(ROOT, "outputs", "lineup_backups")
F = [f"F{i}" for i in range(1, 9)]
F1_TOL, LO, HI = 0.005, 11.0, 11.05
STUCK_F1, STUCK_REST = 0.30, 0.05


def r(a, b):
    """F1 = a, F2-F8 = b."""
    return [a] + [b] * 7


def _fold(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


# ---------------------------------------------------------------- FPL flags + recent starts
def fpl_flags():
    """(team, player) -> (cap, status, news) for every player FPL flags (status != 'a' or chance < 100).
    Live bootstrap-static; falls back to the local playerstats snapshot (may lag a day)."""
    roster = ingest.load_fpl_players()[["player_id", "name", "team"]]
    key = {pid: (t, n) for pid, n, t in zip(roster.player_id, roster.name, roster.team)}
    try:
        req = urllib.request.Request("https://fantasy.premierleague.com/api/bootstrap-static/",
                                     headers={"User-Agent": "Mozilla/5.0"})
        els = json.load(urllib.request.urlopen(req, timeout=30))["elements"]
        src = "live FPL"
    except Exception as exc:                                    # offline: local snapshot
        ps = pd.read_csv(os.path.join(config.FPL_DATA_DIR, "playerstats.csv"))
        ps = ps.sort_values("gw").drop_duplicates("id", keep="last")
        els = ps.to_dict("records")
        src = f"local playerstats (live fetch failed: {exc})"
    out = {}
    for e in els:
        st, c = str(e.get("status", "a")), e.get("chance_of_playing_next_round")
        c = None if c is None or (isinstance(c, float) and pd.isna(c)) else float(c)
        if st == "a" and (c is None or c >= 100):
            continue
        cap = c / 100 if c is not None else (0.75 if st == "d" else 0.0)
        k = key.get(e["id"])
        if k:
            out[k] = (cap, st, str(e.get("news", "") or ""))
    return out, src


def recent_starts(n=3):
    """(team, player) -> starts in the last n gameweeks with data (local FPL gameweek files)."""
    base = os.path.join(config.FPL_DATA_DIR, "By Gameweek")
    gws = []
    for g in range(38, 0, -1):
        f = os.path.join(base, f"GW{g}", "player_gameweek_stats.csv")
        if os.path.exists(f):
            x = pd.read_csv(f, usecols=["id", "starts"])
            if x["starts"].sum() > 0:
                gws.append((g, x))
        if len(gws) == n:
            break
    if not gws:
        return {}, []
    roster = ingest.load_fpl_players()[["player_id", "name", "team"]]
    tot = pd.concat([x for _, x in gws]).groupby("id")["starts"].sum()
    m = roster.assign(starts=roster.player_id.map(tot).fillna(0))
    return {(t, p): int(s) for t, p, s in zip(m.team, m.name, m.starts)}, [g for g, _ in gws]


# ---------------------------------------------------------------- check
def load():
    sl = pd.read_csv(LINEUPS)
    sl["Player"] = names.apply_player_names(sl["Player"])
    return sl


def check(sl=None, flags=None, verbose=True):
    """Print findings; return the number of HARD failures."""
    sl = load() if sl is None else sl
    if flags is None:
        flags, src = fpl_flags()
    else:
        src = "given"
    hard, warn = [], []
    vals = sl[F].apply(pd.to_numeric, errors="coerce")
    if vals.isna().any().any():
        hard += [f"blank/non-numeric value: {r.Team} / {r.Player}" for r in sl[vals.isna().any(axis=1)].itertuples()]
    if ((vals < 0) | (vals > 1)).any().any():
        hard += [f"value outside 0..1: {r.Team} / {r.Player}" for r in sl[((vals < 0) | (vals > 1)).any(axis=1)].itertuples()]
    dup = sl[sl.duplicated(["Team", "Player"], keep=False)]
    hard += [f"duplicate row: {t} / {p}" for t, p in dup[["Team", "Player"]].drop_duplicates().itertuples(index=False)]
    sums = vals.groupby(sl["Team"]).sum()
    for t, row in sums.iterrows():
        if abs(row["F1"] - 11) > F1_TOL:
            hard.append(f"{t}: F1 sums to {row['F1']:.3f} (must be 11)")
        bad = {c: round(row[c], 3) for c in F[1:] if not (LO - F1_TOL <= row[c] <= HI + F1_TOL)}
        if bad:
            hard.append(f"{t}: F2-F8 outside [11, 11.05]: {bad}")
    for (t, p), (cap, st, news) in flags.items():
        m = (sl.Team == t) & (sl.Player == p)
        if m.sum() == 1 and float(vals.loc[m, "F1"].iloc[0]) > cap + 1e-9:
            hard.append(f"{t} / {p}: F1 {float(vals.loc[m, 'F1'].iloc[0]):.2f} above FPL flag {cap:.2f} "
                        f"({st}; {news[:60]})")
    rest = vals[F[1:]].max(axis=1)
    for r_ in sl[(vals["F1"] >= STUCK_F1) & (rest < STUCK_REST)].itertuples():
        warn.append(f"STUCK {r_.Team} / {r_.Player}: F1 {r_.F1:.2f} but F2-F8 ~0 - an F1-only edit? "
                    f"(lost at the next roll unless carried)")
    starts, gws = recent_starts()
    if gws:
        low = sl[(vals["F1"] < 0.10) & (vals["F2"] < 0.10)]
        for r_ in low.itertuples():
            s = starts.get((r_.Team, r_.Player), 0)
            if s >= 2:
                fl = flags.get((r_.Team, r_.Player))
                note = f"flag {fl[1]} {fl[0]:.2f}: {fl[2][:50]}" if fl else "no FPL flag"
                warn.append(f"LOW   {r_.Team} / {r_.Player}: started {s} of GW{min(gws)}-{max(gws)} "
                            f"but F1 {r_.F1:.2f} / F2 {r_.F2:.2f} ({note})")
    if verbose:
        print(f"lineup check: {len(sl)} rows, {sl.Team.nunique()} teams; flags from {src}")
        for h in hard:
            print("  FAIL ", h)
        for w in warn:
            print("  WARN ", w)
        print(f"  -> {len(hard)} failure(s), {len(warn)} warning(s)" + ("" if hard else " - sums/caps OK"))
    return len(hard)


# ---------------------------------------------------------------- apply
def _load_sets(path):
    spec = importlib.util.spec_from_file_location("lineup_sets", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod.S


def apply_sets(sl, S, flags):
    sl = sl.copy()
    cap = {k: v[0] for k, v in flags.items()}
    SET = set()
    for t, d in S.items():
        if t not in set(sl.Team):
            raise SystemExit(f"unknown team {t!r}")
        for p, v in d.items():
            m = (sl.Team == t) & (sl.Player == p)
            if m.sum() != 1:                              # unique prefix match (accent-folded)
                c2 = sl[(sl.Team == t) & sl.Player.map(lambda q: _fold(q).startswith(_fold(p)))]
                if len(c2) != 1:
                    near = sl[(sl.Team == t) & sl.Player.str.contains(p.split()[-1][:5], case=False)].Player.tolist()
                    raise SystemExit(f"{t}: can't find {p!r} (near: {near})")
                print(f"  resolve {p} -> {c2.Player.item()}")
                p = c2.Player.item()
                m = (sl.Team == t) & (sl.Player == p)
            if isinstance(v, list):
                vals = v + [None] * (8 - len(v))
            else:
                carry = float(sl.loc[m, F[1:]].max(axis=1).iloc[0]) < STUCK_REST and v >= STUCK_F1
                vals = [v] + ([v] * 7 if carry else [None] * 7)
                if carry:
                    print(f"  carry {t} / {p}: F2-F8 were ~0 -> {v} (use [x] to set F1 only)")
            for c, x in zip(F, vals):
                if x is None:
                    continue
                if c == "F1":
                    x = min(x, cap.get((t, p), 1.0))
                sl.loc[m, c] = x
                SET.add((t, p, c))
    for (t, p), c in cap.items():                         # FPL flag caps F1
        m = (sl.Team == t) & (sl.Player == p)
        if m.sum() == 1 and sl.loc[m, "F1"].item() > c + 1e-9:
            print(f"  cap   {t} / {p}: F1 {sl.loc[m, 'F1'].item():.2f} -> {c:.2f}")
            sl.loc[m, "F1"] = c

    def fit(t, c, lo, hi):
        g = sl[sl.Team == t]
        s = g[c].sum()
        tgt = min(max(s, lo), hi)
        if abs(s - tgt) < 1e-6:
            return
        unset = g[(g[c] > 0) & (g[c] < 1) & ~g.Player.map(lambda p: (t, p, c) in SET)]
        if tgt < s:                                       # trim: backups (<= .5) first
            pool = unset[unset[c] <= .5]
            if pool[c].sum() < (s - tgt) * 2:
                pool = unset
        else:                                             # fill: flagged players never pushed up in F1
            pool = unset if c != "F1" else unset[~unset.Player.map(lambda p: cap.get((t, p), 1) < 1)]
        if len(pool) == 0 or pool[c].sum() < 1e-6:
            print(f"  !! no pool to rebalance {t} {c} (sum {s:.3f}) - adjust the sets")
            return
        f = max((pool[c].sum() + tgt - s) / pool[c].sum(), 0)
        if f > 1.6 or f < .5:
            print(f"  factor {f:.2f} {t} {c} pool={list(pool.Player.str[:14])}")
        sl.loc[pool.index, c] = (pool[c] * f).clip(upper=1).round(4)

    for t in sl.Team.unique():
        for _ in range(4):                                # the 1.0 clip can leave a small shortfall
            fit(t, "F1", 11, 11)
            for c in F[1:]:
                fit(t, c, LO, HI)
    return sl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    a = sub.add_parser("apply")
    a.add_argument("sets")
    a.add_argument("--apply", action="store_true", help="write the file (default: diff only)")
    args = ap.parse_args()

    if args.cmd == "check":
        sys.exit(1 if check() else 0)

    raw = pd.read_csv(LINEUPS)
    sl = load()
    flags, src = fpl_flags()
    print(f"flags from {src}")
    new = apply_sets(sl, _load_sets(args.sets), flags)
    d = new.merge(sl, on=["Player", "Team"], suffixes=("", "_o"))
    for _, x in d.iterrows():
        if any(abs(x[c] - x[c + "_o"]) > .015 for c in F):
            print(f"  {x.Team[:13]:13} {x.Player[:22]:22} "
                  + " ".join(f"{int(round(x[c + '_o'] * 100))}>{int(round(x[c] * 100))}" for c in F))
    fails = check(new, flags)
    if not args.apply:
        print("\n(diff only - add --apply to write)")
        return
    if fails:
        sys.exit("NOT written: fix the failures above first.")
    os.makedirs(BACKUP_DIR, exist_ok=True)
    bak = os.path.join(BACKUP_DIR, f"starting_lineups_{datetime.now():%Y%m%d_%H%M%S}.csv")
    shutil.copy(LINEUPS, bak)
    new["Player"] = raw["Player"].values                  # keep the file's own spellings
    new.to_csv(LINEUPS, index=False)
    print(f"written ({len(new)} rows); backup {os.path.relpath(bak, ROOT)}")


if __name__ == "__main__":
    main()
