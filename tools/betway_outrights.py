# -*- coding: utf-8 -*-
"""Scrape Betway's Premier League OUTRIGHT markets (title / top-6 / relegation) into the consensus
odds files the pipeline reads. Companion to tools/betway.py (match markets).

    env/Scripts/python tools/betway_outrights.py            # live fetch
    env/Scripts/python tools/betway_outrights.py --har F.har # parse a saved capture instead

Writes RAW Betway decimal odds to inputs/{title,relegation,top6}_odds.csv as `book_1`; season_probs
then de-margins with the flat MARGIN_SEASON (=1.08), which matches Betway's measured ~8% outright
margin — so raw-odds + flat-1.08 reproduces the exact de-margin (per-team relegation Yes/No, and the
winners=K markets summing to K). Markets used:
  - title       : "Premier League - Winner"        (one market, team odds)
  - top6        : "Premier League - Top 6"          (winners=6 market, team odds)
  - relegation  : per-team "To Be Relegated - <Team>" YES odds — more current than the main
                  "Premier League - Relegation" market (which carries stale outliers, e.g. a
                  Bournemouth 3.0 vs the 2-way's 10.0). FALLS BACK to the main market for the few
                  safe teams (Arsenal/Liverpool/…) that get no per-team market.

ALSO archives the FULL team outright board — Winner / Top 2 / Top 4 / Top 5 / Top 6 / To Finish In
Top Half / Bottom Half / Bottom / Relegation — week-by-week to inputs/historical_outright_odds.csv
(long format: Season, Gameweek, market, Team, odds_decimal, scraped; keyed by Season+Gameweek, upsert
so re-running a GW replaces its snapshot). The pipeline does NOT read this file — it's a raw data lake
for future prediction work (e.g. calibrating a season-strength model against how the board moves).
"""
import argparse
import datetime
import json
import os
import re
import sys
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fpl_pipeline import config, ingest  # noqa: E402
from fpl_pipeline.names import apply_team_names  # noqa: E402
from tools.betway import BASE, COMMON, HEADERS  # noqa: E402  (reuse the working client)

OUTRIGHT_PATH = "FeedsOutright/Events/OutrightLeagues"
OUTRIGHT_PARAMS = {"regionId": "england", "sportId": "soccer"}
PL_EVENT = "Premier League"
FILES = {"title": ("Premier League - Winner", "title_odds.csv"),
         "top6": ("Premier League - Top 6", "top6_odds.csv")}


_PL_EVENT_RE = re.compile(r"^Premier League(\s+\d{2,4}/\d{2})?$")   # "Premier League" or "Premier League 26/27"


def _pl_event_id(d):
    """Betway sometimes suffixes the season onto the event name; match either form."""
    return next((e["eventId"] for e in d["events"] if _PL_EVENT_RE.match(e["name"].strip())), None)


def _suffix(market_name):
    """'Premier League 2026/27 - Top 6' -> 'Top 6' (market names carry an optional season label)."""
    return market_name.split(" - ", 1)[1] if " - " in market_name else market_name


def canon(name):
    return apply_team_names(pd.Series([str(name).strip()]))[0]


def fetch(har=None):
    if har:
        h = json.load(open(har, encoding="utf-8"))
        for e in h["log"]["entries"]:
            if "FeedsOutright" in e["request"]["url"] and e["response"]["content"].get("text"):
                return json.loads(e["response"]["content"]["text"])
        raise SystemExit(f"no FeedsOutright entry with a body in {har} (a 304 cache-hit has none — "
                         "recapture with a hard refresh)")
    for attempt in range(1, 5):                      # Betway sometimes cuts the (large) chunked
        try:                                         # response short — retry before giving up
            r = requests.get(f"{BASE}/{OUTRIGHT_PATH}", params={**COMMON, **OUTRIGHT_PARAMS},
                             headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError,
                requests.exceptions.Timeout, ValueError, requests.exceptions.HTTPError) as e:
            if isinstance(e, requests.exceptions.HTTPError) and e.response.status_code not in (502, 503, 504):
                raise                                # only Betway's brief gateway errors are worth retrying
            if attempt == 4:
                raise
            print(f"  fetch attempt {attempt} failed ({type(e).__name__}); retrying in {3 * attempt}s")
            time.sleep(3 * attempt)


def parse(d):
    price = {p["outcomeId"]: p["priceDecimal"] for p in d["prices"]}
    eid = _pl_event_id(d)
    if eid is None:
        raise SystemExit("no Premier League event in the outrights feed (events: "
                         + ", ".join(e["name"] for e in d["events"]) + ")")
    ocs = [o for o in d["outcomes"] if o["eventId"] == eid]
    mkts = {m["marketId"]: m["name"] for m in d["markets"] if m["eventId"] == eid}

    def market_outcomes(market_name):
        mid = next((k for k, v in mkts.items() if _suffix(v) == _suffix(market_name)), None)
        return {o["name"]: price.get(o["outcomeId"]) for o in ocs if o["marketId"] == mid} if mid else {}

    out = {}
    for key, (mname, _) in FILES.items():
        out[key] = {canon(n): p for n, p in market_outcomes(mname).items() if p}

    # relegation: per-team Yes odds (more current), main-market fallback for uncovered teams
    releg, fb = {}, 0
    for mid, mname in mkts.items():
        if "To Be Relegated -" in mname:
            oo = {o["name"]: price.get(o["outcomeId"]) for o in ocs if o["marketId"] == mid}
            if oo.get("Yes"):
                releg[canon(mname.split("To Be Relegated - ")[1])] = oo["Yes"]
    for n, p in market_outcomes(PL_EVENT + " - Relegation").items():
        if p and canon(n) not in releg:
            releg[canon(n)] = p
            fb += 1
    out["relegation"] = releg
    return out, fb


MIN_MARKET_TEAMS = 5   # fewer teams than this = the market isn't on offer, not a settled boundary


def write_book(odds, fname):
    df = (pd.DataFrame(sorted(odds.items()), columns=["Team", "book_1"])
          .drop_duplicates("Team", keep="first"))
    df.to_csv(os.path.join(config.INPUTS_DIR, fname), index=False)
    return df


def fill_missing_teams(out, teams):
    """A team Betway doesn't list in a market is at a SETTLED BOUNDARY — 0% or 100%. Which one flips
    with the season: early on "not listed" = no-hoper (0%); late on a settled market can mean CLINCHED
    (100%). Infer it from the team's STRENGTH in the OTHER markets (a clinched-top6 side is strong; an
    eliminated one is weak): rank all teams by strength, then a missing team is 100% if it sits in the
    market's achieved band (title=strongest, top6=top 6, relegation=weakest 3), else 0%. Fills `out` in
    place with sentinel odds (0%) or ~1/MARGIN_SEASON odds (100%); returns {market: [f"team X%", ...]}."""
    m = config.MARGIN_SEASON
    sentinel = {"title": config.SENTINEL_TITLE_TOP6, "top6": config.SENTINEL_TITLE_TOP6,
                "relegation": config.SENTINEL_RELEGATION}
    hundred_odds = round(1 / m, 3)                      # de-margins to ~1.0 (100%)
    band = {"title": 1, "top6": 6, "relegation": 3}

    def prob(market, t):
        o = out.get(market, {}).get(t)      # a market may be absent this week (kept file)
        return (1 / o / m) if o else None

    def strength(t):                                   # attacking quality: title + top6 (missing terms = 0)
        return (prob("title", t) or 0.0) + (prob("top6", t) or 0.0)   # strong tops the rank, weak bottoms it

    rank = {t: i for i, t in enumerate(sorted(teams, key=strength, reverse=True))}  # 0 = strongest
    report = {}
    for market in out:
        info = []
        for t in sorted(teams - set(out[market])):
            if market == "relegation":
                is_100 = rank[t] >= len(teams) - band["relegation"]     # among the weakest -> relegated
            else:
                is_100 = rank[t] < band[market]                         # among the strongest -> achieved
            out[market][t] = hundred_odds if is_100 else sentinel[market]
            info.append(f"{t} {'100%' if is_100 else '0%'}")
        report[market] = info
    return report


# Every TEAM finishing-position outright market to archive week-by-week (matched on the suffix after
# the "Premier League [2026/27] - " prefix). The pipeline only USES Winner/Top 6/Relegation; the rest
# are captured purely to build a history for future modelling. Player/novelty markets are skipped.
ARCHIVE_FILE = "historical_outright_odds.csv"
ARCHIVE_SUFFIXES = {"Winner", "Top 2", "Top 4", "Top 5", "Top 6", "To Finish In Top Half",
                    "To Finish In Bottom Half", "To Finish Bottom", "Relegation"}


def _current_gw():
    cols = pd.read_csv(os.path.join(config.INPUTS_DIR, "fixtures.csv"), nrows=0).columns
    m = re.match(r"GW(\d+)", str(cols[1])) if len(cols) > 1 else None
    return int(m.group(1)) if m else None


def archive_outrights(d, dry_run=False):
    """Append every team finishing-position outright market to inputs/historical_outright_odds.csv,
    keyed by (Season, Gameweek), so we build a week-by-week record of the full outright board for
    future prediction work. The pipeline does NOT read this file — it's a raw data lake. Upsert:
    re-running a gameweek replaces that GW's snapshot (last scrape wins)."""
    price = {p["outcomeId"]: p["priceDecimal"] for p in d["prices"]}
    eid = _pl_event_id(d)
    ocs = [o for o in d["outcomes"] if o["eventId"] == eid]
    mkts = {m["marketId"]: m["name"] for m in d["markets"] if m["eventId"] == eid}
    gw, ts = _current_gw(), datetime.date.today().isoformat()
    rows = []
    for mid, name in mkts.items():
        suffix = _suffix(name)
        if suffix not in ARCHIVE_SUFFIXES:
            continue
        for o in ocs:
            if o["marketId"] == mid and price.get(o["outcomeId"]):
                rows.append({"Season": config.SEASON, "Gameweek": gw, "market": suffix,
                             "Team": canon(o["name"]), "odds_decimal": price[o["outcomeId"]], "scraped": ts})
    new = pd.DataFrame(rows, columns=["Season", "Gameweek", "market", "Team", "odds_decimal", "scraped"])
    path = os.path.join(config.INPUTS_DIR, ARCHIVE_FILE)
    if not dry_run:
        if os.path.exists(path):
            old = pd.read_csv(path)
            old = old[~((old["Season"].astype(str) == str(config.SEASON)) & (old["Gameweek"] == gw))]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False)
    return rows, gw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--har", help="parse a saved HAR instead of a live fetch")
    ap.add_argument("--dry-run", action="store_true", help="print, don't write the CSVs")
    a = ap.parse_args()

    d = fetch(a.har)
    out, fb = parse(d)
    teams = set(ingest.load_fpl_players()["team"].dropna())
    # A market Betway isn't offering at all (it pulls Top 6 some weeks) is NOT twenty settled teams:
    # filling it would write 6 sides at 100% and 14 at 0%. Keep last week's file instead.
    absent = [k for k in out if len(out[k]) < MIN_MARKET_TEAMS]
    for k in absent:
        print(f"  WARNING [{k}]: Betway listed only {len(out[k])} team(s) - market not on offer; "
              f"keeping the existing file untouched")
    kept = {k: out.pop(k) for k in absent}
    for market, info in fill_missing_teams(out, teams).items():
        if info:
            print(f"  WARNING [{market}]: {len(info)} team(s) not listed, inferred from other markets "
                  f"-> {', '.join(info)}  (verify late-season boundary calls)")

    fnames = {"title": "title_odds.csv", "top6": "top6_odds.csv", "relegation": "relegation_odds.csv"}
    print(f"Betway PL outrights ({'HAR' if a.har else 'live'}):")
    for key, fname in fnames.items():
        if key in kept:
            print(f"  {fname:<22} NOT written (market absent - previous file kept)")
            continue
        df = write_book(out[key], fname) if not a.dry_run else pd.DataFrame(sorted(out[key].items()),
                                                                           columns=["Team", "book_1"])
        note = f" ({fb} via main-market fallback)" if key == "relegation" and fb else ""
        print(f"  {fname:<22} {len(df):>2} teams{note}"
              + ("  [dry-run]" if a.dry_run else ""))
        # de-margined probabilities the pipeline will derive (implied = 1/odds/MARGIN_SEASON)
        top3 = sorted(((t, 1 / o / config.MARGIN_SEASON) for t, o in out[key].items()),
                      key=lambda x: -x[1])[:3]
        print("     top 3: " + ", ".join(f"{t} {p * 100:.1f}%" for t, p in top3))
        if a.dry_run:
            print(df.to_string(index=False))

    # Archive the FULL outright board week-by-week (not just the 3 pipeline inputs) for future modelling.
    arows, agw = archive_outrights(d, a.dry_run)
    markets = sorted(set(r["market"] for r in arows))
    print(f"\n  archived {len(arows)} rows / {len(markets)} markets -> inputs/{ARCHIVE_FILE} (GW{agw})"
          + ("  [dry-run]" if a.dry_run else ""))
    print(f"     markets: {', '.join(markets)}")


if __name__ == "__main__":
    main()
