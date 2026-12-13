"""Shared logic for GW14-15 'Cut Price Gems': players of one position priced at PRICE_CAP or under
on a fixed date score DOUBLE. One player per club. Unlimited budget.

Price = the master's Cost (refreshed from FPL each pipeline run; matches the live FPL price).
On/after the qualifying date, freeze it so later price moves can't change who qualifies:
    python gw14.py --freeze      -> inputs/fpl_challenge_prices_gw14.csv (used from then on)
Before the date, players sitting right on the line are printed: a rise or fall before the date
changes their status, so check the in-game filter.
"""
import argparse
import os

import pandas as pd

import challenge_core as cc

PRICE_CAP = 6.5


def frozen_path(gw):
    return os.path.join(cc.INPUTS, f"fpl_challenge_prices_gw{gw}.csv")


def apply(df, gw, position, qualify_date, freeze=False):
    path = frozen_path(gw)
    if freeze:
        df[["player_id", "Player Name", "Position", "Cost"]].to_csv(path, index=False)
        print(f"  froze {len(df)} prices to {path}")
    if os.path.exists(path):
        fz = pd.read_csv(path)
        price = df["player_id"].map(dict(zip(fz["player_id"], fz["Cost"]))).fillna(df["Cost"])
        src = f"frozen prices ({os.path.basename(path)})"
    else:
        price = df["Cost"]
        src = f"CURRENT prices - not yet frozen for {qualify_date}"
    df["price"] = price
    pos = df["Position"].eq(position)
    df["boosted"] = pos & (price <= PRICE_CAP + 1e-9)
    df["eff_xp"] = df[cc.XP_COL] * df["boosted"].map({True: 2.0, False: 1.0})
    df["cap_bonus"] = df["eff_xp"]
    if not os.path.exists(path):
        edge = df[pos & price.between(PRICE_CAP - 0.05, PRICE_CAP + 0.15) & (df[cc.XP_COL] > 1.5)]
        for _, r in edge.sort_values(cc.XP_COL, ascending=False).iterrows():
            print(f"  ON THE LINE: {r['Player Name']} ({r['Team']}) £{r['price']:.1f}m -> "
                  f"{'qualifies' if r['boosted'] else 'does NOT qualify'} today; one price change "
                  f"before {qualify_date} would flip it")
    return df, src


def run(gw, position, label, qualify_date, confirmed_not_starting=None, confirmed_starting=None,
        current_team=None, captain=None, now=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-club", type=int, default=1)
    ap.add_argument("--freeze", action="store_true", help=f"freeze today's prices (run on {qualify_date})")
    args = ap.parse_args()

    df = cc.load_players(gw=gw)   # snapshots/gwN.csv if it exists, else the live master
    df = cc.confirm_not_starting(df, list(confirmed_not_starting or []))
    df = cc.confirm_starting(df, list(confirmed_starting or []))
    cc.set_live(df, current_team, captain, now)
    df, src = apply(df, gw, position, qualify_date, args.freeze)

    title = [f"FPL CHALLENGE  |  GW{gw} '{label}'  |  {position}s at £{PRICE_CAP}m or under score DOUBLE",
             f"qualifying price date {qualify_date}; using {src}; {int(df['boosted'].sum())} qualify"]
    cc.solve_and_report(df, args.max_per_club, title, f"{position}<=6.5 x2")
