"""Ingest hand-collected Ladbrokes 'To Be Booked' odds into booking_odds.csv.

Ladbrokes lists nearly the whole squad per match, so for every COMPLETE match this writes the
captured players' real odds AND fills every other roster player in the two teams with that
match's MAX (longest) odds — the least-bookable captured price, a low, conservative booking
chance. Matches with too little data (a stray keeper or two) are left entirely synthetic.

    python tools/ladbrokes_cards.py                         # DEFAULT: fetch the market live
    python tools/ladbrokes_cards.py --dry-run
    python tools/ladbrokes_cards.py --har  odds_raw/lad.har # fallback: saved HAR / detail-service JSON
    python tools/ladbrokes_cards.py --input odds_raw/ladbrokes.html   # fallback: legacy saved HTML

The eurobet detail-service API answers 200 server-to-server (no Cloudflare clearance needed), so a
bare run fetches directly; --har/--input remain as fallbacks. All feed the same resolve + game-max
fill + upsert, and mark the bookings market REAL in the provenance manifest.

Names arrive as 'Surname Given...' (and occasionally already 'Given Surname'); each is resolved
by trying candidate word-orders against the roster, then the shared card name-map
(inputs/card_name_mappings.csv) and an accent/case match. The two teams in a match are inferred
from the resolved players themselves, so no team-name parsing is needed. Upserts by player: the
pipeline never reads match_name, so only the player and price matter.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fpl_pipeline import config, names, provenance  # noqa: E402

BOOKING_FILE = "booking_odds.csv"
BOOKING_CSV = os.path.join(config.ODDS_DIR, BOOKING_FILE)
YELLOW_BET_ID = 12064   # eurobet 'PLAYER TO GET A YELLOW CARD'
# The eurobet detail-service endpoint for the PL yellow-card market. Server-to-server it answers 200
# without Cloudflare clearance (unlike the browser HTML), so --fetch pulls it live; --har stays as a
# fallback if they ever gate it. The trailing id is the market's stable alias code.
YELLOW_URL = ("https://www.ladbrokes.be/detail-service/sport-schedule/services/meeting/"
              "calcio/ing-premier-league/tutte/ammonito-si-47-no_1592484600768?prematch=1&live=0")
FETCH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:154.0) Gecko/20100101 Firefox/154.0",
    "Accept": "application/json, text/plain, */*",
    "X-EB-MarketId": "5", "X-EB-PlatformId": "1", "X-EB-Accept-Language": "en_BE",
}
ROSTER_CSV = os.path.join(config.OUTPUTS_DIR, "fpl_players.csv")
MIN_PLAYERS = 8   # fewer resolved than this -> treat the match as incomplete, leave it synthetic
UNMATCHED_CSV = os.path.join(config.OUTPUTS_DIR, "card_unmatched.csv")
SUSPECT_SIMILARITY = 0.80   # closest-roster similarity at/above which an unmatched name is flagged loudly


def _unmatched_report(unmatched, ros, write=True, match_teams=None):
    """Closest roster player (same two clubs as the match, both name orders) for every unmatched card
    name; written to outputs/card_unmatched.csv so a misspelt real player is visible after the run, not
    only in the console (he otherwise just gets the match's longest price). Returns the frame."""
    import difflib
    by_team = ros.groupby("team")["name"].apply(list).to_dict()
    out = []
    for match, raw in sorted(set(unmatched)):
        home, _, away = match.partition(" v ")
        known = (match_teams or {}).get(match)      # the two clubs inferred from the resolved names
        pool = [n for t in known for n in by_team.get(t, [])] if known else [n for t, ns in by_team.items() for n in ns
                if names._norm(t) in (names._norm(home), names._norm(away))
                or names._norm(home) in names._norm(t) or names._norm(away) in names._norm(t)] or list(ros["name"])
        best, score = "", 0.0
        for cand in candidates(raw):
            for n in pool:
                s = difflib.SequenceMatcher(None, names._norm(cand), names._norm(n)).ratio()
                if s > score:
                    best, score = n, s
        out.append({"match": match, "ladbrokes_name": raw, "closest_roster": best,
                    "similarity": round(score, 3)})
    df = pd.DataFrame(out).sort_values("similarity", ascending=False)
    if write:
        df.to_csv(UNMATCHED_CSV, index=False)
    return df

MATCH_SPLIT = 'event-name prematch-name"><span>'
TEAMS_RE = re.compile(r"^([^<]+)</span><span>([^<]+)</span>")
# a player's title, then the FIRST quota that follows it — the 'Yes' price (the 'No' 1.00 comes after)
PLAYER_RE = re.compile(r'title="([^"]+)"[\s\S]*?<div class="quota"><div>([0-9]+(?:\.[0-9]+)?)</div>')


def _f1_fixture_count():
    """Number of F1 fixtures this gameweek from inputs/fixtures.csv (teams with an opponent / 2);
    10 when the file can't be read."""
    try:
        fx = pd.read_csv(os.path.join(config.INPUTS_DIR, "fixtures.csv"))
        return max(int(fx.iloc[:, 1].notna().sum()) // 2, 1)
    except (OSError, IndexError, ValueError):
        return 10


def _f1_pairs():
    """The current gameweek's pairings {frozenset(home, away)} from inputs/fixtures.csv (first
    Opponent column), or None when the file can't be read. Ladbrokes lists the NEXT gameweek(s)
    too over busy periods; only F1 matches may write prices (2026-12-16)."""
    try:
        fx = pd.read_csv(os.path.join(config.INPUTS_DIR, "fixtures.csv"))
        opp = fx.columns[1]
        return {frozenset((t, o)) for t, o in zip(fx["Team"], fx[opp]) if isinstance(o, str)}
    except (OSError, IndexError, ValueError, KeyError):
        return None


def candidates(raw):
    """Plausible 'Given Surname' orderings of a Ladbrokes 'Surname Given...' name."""
    toks = raw.split()
    if len(toks) == 1:
        return [raw]
    out, seen = [], set()
    for c in (raw,                                    # already Given Surname
              " ".join(toks[1:] + toks[:1]),          # surname is the first token
              toks[-1] + " " + " ".join(toks[:-1]),   # given name is the last token
              " ".join(reversed(toks))):              # full reverse
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def make_resolver(roster_names):
    norm_map = {}
    for n in roster_names:
        norm_map.setdefault(names._norm(n), []).append(n)

    def resolve(raw):
        for cand in candidates(raw):
            mapped = names.apply_card_names(pd.Series([cand])).iloc[0]
            hits = norm_map.get(names._norm(mapped))
            if hits and len(hits) == 1:
                return hits[0]
        return None
    return resolve


def parse_matches(html):
    out = []
    for seg in html.split(MATCH_SPLIT)[1:]:
        m = TEAMS_RE.match(seg)
        if not m:
            continue
        players = [(n.strip(), float(o)) for n, o in PLAYER_RE.findall(seg)]
        out.append((m.group(1).strip(), m.group(2).strip(), players))
    return out


def _yellow_json_blobs(obj):
    """Yield the eurobet detail-service JSON object(s) that carry the yellow-card market, from
    either a HAR (log.entries[].response.content.text) or a raw detail-service JSON."""
    if isinstance(obj, dict) and "log" in obj:
        for e in obj["log"].get("entries", []):
            text = e.get("response", {}).get("content", {}).get("text", "")
            if text and ("ammonito" in text or "YELLOW CARD" in text):
                try:
                    yield json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    continue
    else:
        yield obj


def _parse_detail(doc):
    """eurobet detail-service doc (HAR or raw JSON) -> [(home, away, [(name, decimal_odds)...])...].
    oddValue is decimal odds x100 (285 -> 2.85); only the 'Yes' side (resultCode 1) is taken."""
    out = []
    for j in _yellow_json_blobs(doc):
        for dg in j.get("result", {}).get("dataGroupList", []):
            for item in dg.get("itemList", []):
                ev = item.get("eventInfo", {})
                home = ev.get("teamHome", {}).get("description", "").strip()
                away = ev.get("teamAway", {}).get("description", "").strip()
                players = []
                for bg in item.get("betGroupList", []):
                    if bg.get("betId") != YELLOW_BET_ID:
                        continue
                    for og in bg.get("oddGroupList", []):
                        raw = og.get("oddGroupDescription", "").strip()   # 'Surname Given'
                        yes = next((o.get("oddValue") for o in og.get("oddList", [])
                                    if o.get("resultCode") == 1), None)
                        if raw and yes:
                            players.append((raw, yes / 100.0))
                if players:
                    out.append((home, away, players))
    return out


def parse_har(path):
    return _parse_detail(json.load(open(path, encoding="utf-8")))


def fetch_yellow(url=YELLOW_URL):
    import requests
    r = requests.get(url, headers=FETCH_HEADERS, timeout=30)
    r.raise_for_status()
    return _parse_detail(r.json())


def main():
    ap = argparse.ArgumentParser(description="Ingest Ladbrokes booking odds into the pipeline CSV.")
    src = ap.add_mutually_exclusive_group()   # none given -> fetch live (the default)
    src.add_argument("--input", help="saved Ladbrokes 'To Be Booked' HTML file (fallback)")
    src.add_argument("--har", help="saved HAR / eurobet detail-service JSON (fallback)")
    ap.add_argument("--url", default=YELLOW_URL, help="override the fetch endpoint")
    ap.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    args = ap.parse_args()

    if args.input:
        matches = parse_matches(open(args.input, encoding="utf-8").read())
        if not matches:
            sys.exit("No matches parsed — check the saved HTML is the 'To Be Booked' page.")
    elif args.har:
        matches = parse_har(args.har)
        if not matches:
            sys.exit("No yellow-card market found in the HAR/JSON (expected betId 12064 / 'ammonito').")
    else:                                       # default: fetch live
        matches = fetch_yellow(args.url)
        if not matches:
            sys.exit("Fetched OK but no yellow-card market found (endpoint or betId 12064 changed?).")

    try:                                        # live roster, so new signings resolve before the next pipeline run
        from fpl_pipeline import ingest
        ros = ingest.load_fpl_players()[["name", "team"]]
    except Exception as e:
        print(f"  note: live roster unavailable ({e}) - using {os.path.basename(ROSTER_CSV)}")
        ros = pd.read_csv(ROSTER_CSV)
    resolve = make_resolver(list(ros["name"]))
    team_players = ros.groupby("team")["name"].apply(list).to_dict()

    rows, unmatched, match_teams, tag = {}, [], {}, {}   # rows: player -> odds; tag: player -> match ('[fill]' = game-max)
    f1_pairs = _f1_pairs()
    n_priced, n_later = 0, 0
    for home, away, players in matches:
        resolved = []
        for raw, odds in players:
            hit = resolve(raw)
            (resolved.append((hit, odds)) if hit else unmatched.append((f"{home} v {away}", raw)))
        label = f"{home} v {away}"
        match_teams[label] = [t for t, _ in Counter(ros.set_index("name")["team"].get(n)
                                                    for n, _ in resolved).most_common(2) if t]
        if len(resolved) < MIN_PLAYERS:
            print(f"  SKIP  {label:40} incomplete ({len(resolved)} players) -> stays synthetic")
            continue
        if f1_pairs is not None and frozenset(match_teams[label]) not in f1_pairs:
            # a later gameweek's match (or clubs not identifiable): its prices must not overwrite
            # this gameweek's, nor count towards the 'every match priced' REAL stamp
            print(f"  LATER {label:40} not a current-GW fixture ({' v '.join(match_teams[label]) or '?'}) -> ignored")
            n_later += 1
            continue
        n_priced += 1
        two_teams = [t for t, _ in Counter(ros.set_index("name")["team"].get(n)
                                           for n, _ in resolved).most_common(2)]
        game_max = max(o for _, o in resolved)
        captured = {n for n, _ in resolved}
        for n, o in resolved:
            rows[n] = o
            tag[n] = label
        filled = 0
        for t in two_teams:
            for p in team_players.get(t, []):
                if p not in captured:
                    rows[p] = game_max
                    tag[p] = f"{label} [fill]"
                    filled += 1
        print(f"  OK    {label:40} {len(resolved):>2} real + {filled:>2} @ max {game_max:g} "
              f"({', '.join(two_teams)})")

    if unmatched:
        miss = _unmatched_report(unmatched, ros, write=not args.dry_run, match_teams=match_teams)
        print(f"\n  UNMATCHED ({len(miss)}) - non-FPL depth, or a spelling needing a mapping "
              + ("" if args.dry_run else f"(saved to {os.path.relpath(UNMATCHED_CSV)})") + ":")
        for r in miss.itertuples():
            print(f"    {r.ladbrokes_name:32} closest: {r.closest_roster} ({r.similarity:.2f})")
        sus = miss[miss["similarity"] >= SUSPECT_SIMILARITY]
        if len(sus):
            print(f"\n  !! POSSIBLE MISSPELLED FPL PLAYERS ({len(sus)}) - these roster players got the match's "
                  "LONGEST price (game-max fill), not their own:")
            for r in sus.itertuples():
                print(f"     {r.ladbrokes_name!r} -> {r.closest_roster!r} ({r.match})")
        print("  If any SHOULD be an FPL player, add a row to inputs/card_name_mappings.csv and re-run.")

    new = pd.DataFrame({"match_name": [tag.get(n, "Ladbrokes GW") for n in rows], "date": "",
                        "player_name": list(rows), "odds_decimal": list(rows.values())})
    if args.dry_run:
        print(f"\n[dry-run] would upsert {len(new)} players into {os.path.basename(BOOKING_CSV)}.")
        return
    existing = pd.read_csv(BOOKING_CSV) if os.path.exists(BOOKING_CSV) else \
        pd.DataFrame(columns=["match_name", "date", "player_name", "odds_decimal"])
    kept = existing[~existing["player_name"].isin(new["player_name"])]
    out = pd.concat([kept, new], ignore_index=True)
    out.to_csv(BOOKING_CSV, index=False)
    n_matches = n_priced          # current-GW matches with enough named players (later GWs excluded)
    n_fixtures = _f1_fixture_count()
    if n_matches >= n_fixtures:
        provenance.mark(BOOKING_FILE, "real", "ladbrokes",
                        f"{len(new)} players over {n_matches} priced matches "
                        f"({(~new['match_name'].str.endswith('[fill]')).sum()} own price, "
                        f"{new['match_name'].str.endswith('[fill]').sum()} game-max fill)")
        state_msg = "Bookings marked REAL (provenance)."
    else:
        # The other matches' rows are still the synthetic seed. Stamping the file 'real' here put
        # 8 synthetic matches into the yellow-card archive on 2026-09-01; stay synthetic and the
        # --gw archive withholds the Yellow Card columns (everything else still archives).
        provenance.mark(BOOKING_FILE, "synthetic", "ladbrokes (partial)",
                        f"{n_matches}/{n_fixtures} matches priced ({len(new)} players); "
                        "other matches keep the synthetic seed")
        state_msg = (f"Bookings stay SYNTHETIC in provenance ({n_matches}/{n_fixtures} matches priced): "
                     "the --gw archive withholds the yellow-card columns until every match is priced.")
    print(f"\nWrote {len(new)} players ({len(existing) - len(kept)} replaced); {len(out)} rows total. "
          f"{state_msg}")


if __name__ == "__main__":
    main()
