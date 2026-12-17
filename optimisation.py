import os
import sys
import warnings

import pandas as pd
import pulp

# The two-stage tie-break deliberately re-sets the objective (XP ceiling, then ownership);
# PuLP warns on every objective overwrite, which is expected here, not a problem.
warnings.filterwarnings("ignore", message="Overwriting previously set objective")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpl_pipeline.prices import apply_sell_prices  # noqa: E402


def _purchase_csv(source):
    source = str(source)
    root = (os.path.dirname(os.path.dirname(os.path.abspath(source)))
            if source.lower().endswith('.csv') else os.path.dirname(os.path.abspath(source)) or '.')
    return os.path.join(root, 'inputs', 'purchase_prices.csv')


def load_sheet(source, sheet_name='Players'):
    """Load a data table from the legacy Excel workbook or the fpl_pipeline CSVs.

    Pass the workbook path (.xlsx) to read the named sheet, or the pipeline's master
    players CSV (outputs/players_master.csv). With a CSV source, the 'GW Teams'
    sheet is read from inputs/gw_teams.csv in the repo root.
    """
    source = str(source)
    if source.lower().endswith('.csv'):
        if sheet_name == 'GW Teams':
            root = os.path.dirname(os.path.dirname(os.path.abspath(source)))
            return pd.read_csv(os.path.join(root, 'inputs', 'gw_teams.csv'))
        return pd.read_csv(source)
    return pd.read_excel(source, sheet_name=sheet_name)

DGW_TEAMS = {}
DGW_EXTRA = True
DGW_EXTRA_FACTOR = 1


def apply_dgw_adjustment(df, dgw_teams=DGW_TEAMS, dgw_extra=DGW_EXTRA, dgw_extra_factor=DGW_EXTRA_FACTOR):
    """
    For players whose team is in dgw_teams:
      - F1 XP := F1 XP + F2 XP
      - F2 XP := 0
    Modifies df in place and also returns it for convenience.
    Safe to call even if 'F2 XP' isn't present.
    """
    if 'F1 XP' not in df.columns or 'F2 XP' not in df.columns:
        return df
    if 'Team' not in df.columns:
        return df

    mask = df['Team'].isin(dgw_teams)
    if mask.any():
        if dgw_extra:
            df.loc[mask, 'F1 XP'] = df.loc[mask, 'F1 XP']*(1+dgw_extra_factor)
        else:
            df.loc[mask, 'F1 XP'] = df.loc[mask, 'F1 XP'] + df.loc[mask, 'F2 XP']
            df.loc[mask, 'F2 XP'] = 0

        affected = df.loc[mask, 'Player Name'].tolist() if 'Player Name' in df.columns else []
        print(f"[DGW adjustment] Applied to {len(affected)} players from {sorted(dgw_teams)}")
    return df
# ============================================================
# END TEMPORARY BLOCK
# ============================================================


GENERIC_TEAM = "(any)"   # sentinel team for collapsed fillers; exempt from per-team caps


def collapse_fungible_bench(df, current_team_names, fixture_columns):
    """A non-playing bench filler is a fungible commodity: among players at one position who
    are projected to score ~0 across the WHOLE horizon, only price matters, so the optimiser
    is indifferent between them and the solution enumerator burns near-optimal solutions
    swapping one warm body for another (observed: 25 'distinct' squads differing only in a
    £4.0m 0-XP keeper).

    Per position, collapse the 0-XP crowd to a SINGLE cheapest representative, relabelled
    generically ('Any £4.0m 0-XP DEF'). Owned players are never dropped (they must stay
    transferable). But if the manager ALREADY OWNS a 0-XP filler here, that filler IS the
    slot: a bought generic is only worth offering when it is STRICTLY cheaper than the owned
    one (a real budget-freeing downgrade). A same/higher-price generic is a wasted transfer
    for nothing, so it is dropped and the owned incumbent stands un-churned (otherwise the
    enumerator flips between 'keep your £4.0m keeper' and 'buy an identical £4.0m keeper').

    The optimum is unchanged: the cheapest 0-XP filler was always what it wanted, and for
    outfield slots the optimiser prefers a cheap PLAYING player anyway (bench points), so real
    cheap options remain to keep every squad feasible. A player with 0 XP now but real XP later
    (injury ramp) has max fixture XP > 0 and is never collapsed. Returns (df, {pos: name}).
    """
    owned = {n.strip() for n in current_team_names}
    never_plays = df[fixture_columns].max(axis=1) < 0.05
    owned_mask = df['Player Name'].astype(str).str.strip().isin(owned)
    pos_norm = df['Position'].astype(str).str.upper().replace({'GKP': 'GK'})
    generics = {}
    df = df.copy()
    drop = []
    for pos in ('GK', 'DEF', 'MID', 'FWD'):
        fungible = (pos_norm == pos) & never_plays
        owned_fung = df.index[fungible & owned_mask]
        non_owned = list(df.index[fungible & ~owned_mask])
        if len(owned_fung):
            # Owned filler is the incumbent: keep only non-owned fillers strictly cheaper
            # than it (a genuine downgrade); drop the same/higher-price ones as pure churn.
            floor = df.loc[owned_fung, 'Cost'].min()
            drop.extend(i for i in non_owned if df.loc[i, 'Cost'] >= floor)
            non_owned = [i for i in non_owned if df.loc[i, 'Cost'] < floor]
            min_to_collapse = 1     # even one surviving downgrade becomes the generic option
        else:
            min_to_collapse = 2     # no incumbent: collapse only when it would otherwise churn
        if len(non_owned) >= min_to_collapse:
            rep = min(non_owned, key=lambda i: df.loc[i, 'Cost'])
            name = f"Any £{df.loc[rep, 'Cost']:.1f}m 0-XP {pos}"
            df.loc[rep, 'Player Name'] = name
            df.loc[rep, 'Team'] = GENERIC_TEAM   # no committed team - exempt from per-team caps
            generics[pos] = name
            drop.extend(i for i in non_owned if i != rep)
    if drop:
        df = df.drop(index=drop)
    return df, generics


SQUAD_SLOTS = {'GK': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}


def find_dominated(df, fixtures, keep_idx=(), unavailable_idx=(), num_solutions=1,
                   max_defensive_players_per_team=3):
    """Non-owned players the optimiser can provably never pick, so the ILP need not carry them.

    Player q DOMINATES p (same position) when q costs no more and has XP >= p's in EVERY fixture used
    (XP drives the starter, captain, bench and chip terms), plus 'F1 XP Raw' when present (it picks the
    fielded F1 XI). Exact ties are broken by row order, so two identical players never knock each other
    out. Start chance enters the objective ONLY through vice-captain cover, which the LP gives just to
    each fixture's top VICE_CANDIDATES players by XP: those players are never dropped, so the cover
    terms - and the candidate lists themselves - are exactly as without pruning, and for everyone else
    XP is the whole story. (A plain "start chance >=" test would be the wrong condition: a riskier
    captain earns MORE cover.)

    p is dropped when its dominators span at least SLOTS + BLOCKED + (num_solutions - 1) clubs:
    a squad holding p has at most SLOTS - 1 other players at p's position and at most BLOCKED clubs
    already at their cap (15 players / 3 = 5 full clubs; for GK/DEF with a tighter defensive cap,
    + 7 // cap clubs at that cap), so at least one dominator - num_solutions of them, to keep the
    listed alternatives intact - can always be swapped in for p, no dearer and no worse anywhere.
    Every pruned player's dominators include a kept player above it (the order is transitive), so
    dropping them all at once is safe. keep_idx (owned, forced-in) and the cover candidates are never dropped; unavailable_idx
    (forced-out) never count as dominators.

    Returns a DataFrame indexed like df for the dropped players: 'Example dominator' (the best kept
    dominator by total XP) and 'Dominator clubs'.
    """
    import numpy as np
    keep_idx, unavailable_idx = set(keep_idx), set(unavailable_idx)
    vals = []
    for f in fixtures:
        xp = df[f'{f} XP'].fillna(0.0)
        vals.append(xp.to_numpy(float))
        pos_xp = [i for i in df.index if xp[i] > 0]                    # same ranking as _vice_cover_expr
        keep_idx |= set(sorted(pos_xp, key=lambda i: -xp[i])[:VICE_CANDIDATES])
    if 'F1 XP Raw' in df.columns and fixtures and fixtures[0] == 'F1':
        vals.append(pd.to_numeric(df['F1 XP Raw'], errors='coerce').fillna(0.0).to_numpy(float))
    V = np.column_stack(vals)
    cost = df['Cost'].to_numpy(float)
    team = df['Team'].astype(str).to_numpy()
    pos = df['Position'].astype(str).to_numpy()
    total = df[[f'{f} XP' for f in fixtures]].fillna(0.0).sum(axis=1).to_numpy(float)
    labels = list(df.index)
    eps = 1e-9
    dom = {}                                         # row position -> positions of its dominators
    for ps in SQUAD_SLOTS:
        rows = np.flatnonzero(pos == ps)
        if len(rows) == 0:
            continue
        geq = (V[rows][:, None, :] >= V[rows][None, :, :] - eps).all(axis=2)      # [q, p]: q >= p everywhere
        gt = (V[rows][:, None, :] > V[rows][None, :, :] + eps).any(axis=2)
        cheaper = cost[rows][:, None] <= cost[rows][None, :] + eps
        tie_order = rows[:, None] < rows[None, :]
        D = geq & cheaper & (gt | (cost[rows][:, None] < cost[rows][None, :] - eps) | tie_order)
        np.fill_diagonal(D, False)
        for j, r in enumerate(rows):
            q = [rows[k] for k in np.flatnonzero(D[:, j]) if labels[rows[k]] not in unavailable_idx]
            dom[r] = q
    out = []
    for r, q in dom.items():
        lab = labels[r]
        if lab in keep_idx:
            continue
        ps = pos[r]
        blocked = 5
        if ps in ('GK', 'DEF') and max_defensive_players_per_team < 3:
            blocked += 7 // max(1, max_defensive_players_per_team)
        need = SQUAD_SLOTS[ps] + blocked + max(0, num_solutions - 1)
        clubs = len(set(team[k] for k in q))
        if clubs >= need:
            out.append((r, clubs))
    pruned = {r for r, _ in out}
    rows_out = []
    for r, clubs in out:
        kept = [k for k in dom[r] if k not in pruned]
        best = max(kept, key=lambda k: total[k]) if kept else None
        rows_out.append({'_row': labels[r], 'Dominator clubs': clubs,
                         'Example dominator': df['Player Name'].iloc[best] if best is not None else ''})
    res = pd.DataFrame(rows_out, columns=['_row', 'Dominator clubs', 'Example dominator'])
    return res.set_index('_row')


def load_current_team(excel_file, sheet_name='GW Teams'):
    # Read the GW Teams sheet
    df_teams = load_sheet(excel_file, sheet_name)

    # Find the rightmost column with data (current gameweek)
    last_col_idx = df_teams.shape[1] - 1
    while last_col_idx > 0 and df_teams.iloc[:, last_col_idx].isna().all():
        last_col_idx -= 1

    current_gw_column = df_teams.columns[last_col_idx]
    current_team_names = df_teams.iloc[:, last_col_idx].dropna().tolist()
    if len(current_team_names) != 15:
        raise SystemExit(f"gw_teams column {current_gw_column} has {len(current_team_names)} players, not 15 - "
                         f"finish filling it (the rightmost non-empty column is read as the current squad)")

    return current_team_names, current_gw_column


def _fold(name):
    """Accent- and case-insensitive key for matching names ('Muharemović' == 'muharemovic')."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def resolve_squad_names(master_names, names):
    """Map each squad name to its EXACT master spelling, so every downstream lookup (which is exact:
    sell prices, the timing plan, collapse_fungible_bench) finds him. Order: exact -> accent/case-folded
    exact -> UNIQUE substring (plain text, folded). Unmatched or ambiguous names stop the run with the
    candidates listed, instead of the optimiser silently working with 14 players ("No solutions found!")."""
    master = pd.Series(list(master_names), dtype=str).str.strip()
    folded = master.map(_fold)
    out, problems = [], []
    for nm in names:
        n = str(nm).strip()
        if (master == n).any():
            out.append(n)
            continue
        hit = master[folded == _fold(n)].unique()
        if len(hit) == 0:
            hit = master[folded.str.contains(_fold(n), regex=False)].unique()
        if len(hit) == 1:
            print(f"  note: squad name '{n}' matched to master '{hit[0]}' (update gw_teams.csv / purchase_prices.csv)")
            out.append(hit[0])
        elif len(hit) == 0:
            problems.append(f"'{n}' - not in the players master (left the league? renamed?)")
        else:
            problems.append(f"'{n}' - ambiguous: {', '.join(sorted(hit)[:6])}")
    if problems:
        raise SystemExit("squad names that don't resolve to exactly one player:\n  " + "\n  ".join(problems))
    return out


def _f1_gameweek_from_fixtures():
    """F1's ACTUAL gameweek, from inputs/fixtures.csv's first opponent column header
    ('GW3 Opponent' -> 3). This is the source of truth for what GW the F1 fixture is — the
    gw_teams column can lag it (your current squad stays filed under last week's GW until you
    record the new one), which would mis-label the chip plan (F2 shown as the current GW, not GW+1).
    Returns None if it can't be read (caller falls back to the gw_teams column)."""
    try:
        root = os.path.dirname(os.path.abspath(__file__))
        cols = pd.read_csv(os.path.join(root, "inputs", "fixtures.csv"), nrows=0).columns
        head = str(cols[1]).upper().replace("GW", "").strip()
        digits = "".join(ch for ch in head if ch.isdigit())
        return int(digits) if digits else None
    except Exception:
        return None


def analyse_current_team(excel_file, current_team_names, num_fixtures=6, fixture_weights=None,
                         players_sheet='Players', additional_budget=0.0):
    # Set default weights
    if fixture_weights is None:
        fixture_weights = [1.0, 0.85, 0.7, 0.55, 0.4, 0.25]

    weights = fixture_weights[:num_fixtures]

    # Load player data
    df = load_sheet(excel_file, players_sheet)
    df.columns = df.columns.str.strip()
    apply_dgw_adjustment(df)  # TEMPORARY
    apply_sell_prices(df, current_team_names, _purchase_csv(excel_file), quiet=True)

    # Define fixture columns
    fixture_columns = [f'F{i + 1} XP' for i in range(min(num_fixtures, len(weights)))]

    # Calculate weighted total XP
    df['Weighted_Total_XP'] = 0
    for i, fixture_col in enumerate(fixture_columns):
        weight = weights[i]
        df['Weighted_Total_XP'] += df[fixture_col] * weight

    # Find current team players in the database
    current_team_players = []
    missing_players = []

    for player_name in current_team_names:
        # Try exact match first
        matches = df[df['Player Name'].str.strip() == player_name.strip()]

        if len(matches) == 0:
            # Try partial match if exact match fails
            matches = df[df['Player Name'].str.contains(player_name.strip(), case=False, na=False)]

        if len(matches) > 0:
            current_team_players.append(matches.iloc[0])
        else:
            missing_players.append(player_name)
            print(f"Warning: Could not find player '{player_name}' in database")

    if missing_players:
        print(f"\nMissing players: {missing_players}")
        print("Please check player names or update the database")

    # Create current team DataFrame
    current_team_df = pd.DataFrame(current_team_players)

    if len(current_team_df) == 0:
        print("Error: No current team players found in database!")
        return None, 0, {}

    # Calculate team statistics
    team_value = current_team_df['Cost'].sum()
    total_budget = team_value + additional_budget
    total_weighted_points = current_team_df['Weighted_Total_XP'].sum()

    # Position breakdown
    position_counts = current_team_df['Position'].value_counts()

    # Team breakdown
    team_counts = current_team_df['Team'].value_counts()

    analysis = {
        'team_value': team_value,
        'additional_budget': additional_budget,
        'total_budget': total_budget,
        'total_weighted_points': total_weighted_points,
        'position_counts': position_counts,
        'team_counts': team_counts,
        'avg_points_per_fixture': total_weighted_points / num_fixtures,
        'num_players_found': len(current_team_df),
        'missing_players': missing_players
    }

    return current_team_df, total_weighted_points, analysis


def display_current_team_analysis(current_team_df, analysis, num_fixtures, weights):
    if current_team_df is None or len(current_team_df) == 0:
        print("No current team data to display!")
        return

    # Points summary
    print(f"\nPOINTS SUMMARY ({num_fixtures} fixtures):")
    print(f"  Total Weighted Points: {analysis['total_weighted_points']:.2f}")
    print(f"  Average per Fixture: {analysis['avg_points_per_fixture']:.2f}")
    print(f"  Fixture Weights: {[f'{w:.2f}' for w in weights]}")

    # Position requirements check
    print(f"\nPOSITION REQUIREMENTS:")
    required = {'GK': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}
    for pos, req_count in required.items():
        actual_count = analysis['position_counts'].get(pos, 0)
        status = "✓" if actual_count == req_count else "✗"
        print(f"  {pos}: {actual_count}/{req_count} {status}")

    # Team limits check
    print(f"\nTEAM LIMITS (max 3 per team):")
    for team, count in analysis['team_counts'].items():
        status = "✓" if count <= 3 else "✗"
        print(f"  {team}: {count}/3 {status}")

    if analysis['missing_players']:
        print(f"\nMISSING PLAYERS:")
        for player in analysis['missing_players']:
            print(f"  - {player}")


# Outfield bench priced by sub order: slot 1 is the autosub workhorse (~25-30% of
# weeks), slot 2 covers double absences (~5%), slot 3 almost never comes on.
BENCH_SLOT_WEIGHTS = (0.25, 0.05, 0.01)   # = the live call and tools/chip_history.py (re-tested 2026-12-13, tools/rotation_replay.py)

# THE weekly horizon. _live_run, tools/chip_history.py and tools/league_differentials.py all read this
# (and the two weight tuples below), so changing it here changes every tool (2026-12-16).
NUM_FIXTURES = 10

# --- Fixture weights are TWO separate discounts, kept apart because they have
# different causes, different evidence, and change on different schedules. ---
#
# 1. OWNERSHIP ("can I still fix it?"). A bad F6 fixture is recoverable with a
#    transfer; a bad F1 is not. So far fixtures are worth less regardless of how well
#    we forecast them. Decays at the squad churn rate: ~1.2 transfers/week over 15
#    players = 8%/gameweek, i.e. 0.92 ** (k - 1). Roughly constant across a season. 15 long so any
#    num_fixtures up to 15 works.
OWNERSHIP_WEIGHTS = tuple(round(0.92 ** k, 3) for k in range(15))

# 2. RELIABILITY ("how much do we trust the projection?"). MEASURED IN POINTS SPACE
#    (tools/reliability_check.py, 2026-09-02): for every archived week M, the XP projected at M
#    for fixture F{k} vs the FPL points the player actually scored in that gameweek; skill = 1 -
#    MAE(XP)/MAE(positional-mean XP), normalised to F1. 2025-26 GW16-29, ~9,800 forecasts per
#    horizon: F1 0.358, F2 0.305, F3 0.255, F4 0.224, F5 0.195, F6 0.169 -> relative 1.00,
#    0.85, 0.71, 0.63, 0.55, 0.47. So F2_VS_F1 = 0.85 is now a measurement, not an assumption
#    (it was assumed at exactly that for a year), F3-F5 were undervalued by the old vector and
#    the old flat F6-F8 tail (~0.48) was optimistic: the decline is a steady ~0.08 per week.
#    F7/F8 could not be measured (the 2025-26 archive carried no F7/F8 XP) and continue that
#    slope. Points-space is the right yardstick: it includes rotation, injuries and blanks,
#    which an odds-space skill never has to face (odds-space reads ~0.73 -> 0.64 over F3-F8).
#    CAVEATS: measured on the projections as archived at the time (older models; the 2026-09
#    rating/GBM/stack changes should lift F3-F6 a little) and in the mid-season regime only.
#    Re-measure once the 2026-27 archive holds ~10 weeks. Old vector, for reference:
#    (1.0, 0.850, 0.616, 0.578, 0.503, 0.498, 0.481, 0.472).
#    RE-MEASURED 2026-12-10 on 2026-27 GW1-13 (current models; 49,533 forecast/outcome rows, F1 8,544
#    ... F8 3,849): skill F1 0.356, F2 0.294, F3 0.262, F4 0.240, F5 0.227, F6 0.216, F7 0.212, F8 0.200
#    -> relative 1.00, 0.83, 0.74, 0.68, 0.64, 0.61, 0.60, 0.56. Flatter than 2025-26 from F4 on (the
#    newer rating/GBM models hold up further out), and F7/F8 are now measured, not extrapolated. The
#    8-week forecast-ranking test can't separate the rows (Spearman 0.756 for all; top-30 share
#    0.637-0.641), so this follows the direct skill measurement. Previous (2025-26) row, for reference:
#    (1.0, 0.850, 0.710, 0.630, 0.550, 0.470, 0.400, 0.330).
#    F9+ can't be measured (the archive stops at F8): extended at -0.025/wk.
RELIABILITY_WEIGHTS = (1.0, 0.826, 0.735, 0.675, 0.637, 0.605, 0.595, 0.563,
                       0.54, 0.515, 0.49, 0.465, 0.44, 0.415, 0.39)


def combine_fixture_weights(ownership=None, reliability=None, num_fixtures=8):
    """Multiply the two discounts into the single weight vector the optimiser uses,
    normalised so F1 = 1.0. Pass either component to explore it in isolation."""
    own = list(ownership or OWNERSHIP_WEIGHTS)[:num_fixtures]
    rel = list(reliability or RELIABILITY_WEIGHTS)[:num_fixtures]
    if len(own) < num_fixtures or len(rel) < num_fixtures:
        raise ValueError(f"need {num_fixtures} ownership and reliability weights "
                         f"(got {len(own)} and {len(rel)})")
    combined = [o * r for o, r in zip(own, rel)]
    return [w / combined[0] for w in combined]


_TC_XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
_TC_XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
_TC_SQUAD = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


def _tc_best_squad_rich(d, budget, fcols, w, g, current_idx, max_transfers,
                        bench_slot_weights, gk_bench_weights, max_def_per_team=2, pool_per_pos=40,
                        gate=None, _values=False, exclude=None, base_values=None,
                        force_in=None, force_out=None):
    """Best 15-squad (<= max_transfers from current_idx) maximising the WEIGHTED per-fixture value
    over fixtures g..N-1 WITH per-fixture captaincy (the top starter doubles each fixture) and
    bench-slot weights — the SAME objective gw_xp and the main optimiser use, so timing SELECTION
    and SCORING agree (the old flat-column _tc_best_squad was captaincy/bench-blind and picked players
    the scoring then graded differently). Pre-filters to the current squad + the top `pool_per_pos`
    per position on the flat weighted column so the per-fixture ILP stays tractable. Returns the
    15-set or None.

    `gate` = (min_f1_gain, min_total_gain, min_remaining_gain): the main run's min-gain gate, applied
    to THIS step's move against the squad it starts from — raw XI+captain at fixture g, weighted total
    incl bench over g..N-1, weighted XI+captain over g+1..N-1. A move that fails it (e.g. a signing who
    would only sit on the bench this week) is not allowed; returns None when no move clears it.

    `exclude` = squads (15-sets of row indices) that may NOT be returned - used to list the next-best
    distinct alternatives. `base_values` = a precomputed (total, f1, tail) for the no-move squad, so
    repeated calls from the same squad/fixture don't re-solve the gate's baseline.
    `force_in` / `force_out` = row indices that MUST / must NOT be in the returned squad (the main
    run's force_include_players / force_exclude_players)."""
    N = len(w)
    rem = list(range(g, N))
    objcol = f"_obj{g}"
    keep = set(current_idx) | set(force_in or [])                    # current squad + forced-in always eligible
    for pos in _TC_SQUAD:
        p = d.index[d["Position"] == pos]
        keep |= set(d.loc[p].nlargest(pool_per_pos, objcol).index)  # + strongest transfer targets
    keep -= set(force_out or []) - set(current_idx)                   # an excluded non-owner never enters
    idx = sorted(keep)
    cur = set(current_idx)
    prob = pulp.LpProblem("tcr", pulp.LpMaximize)
    sq = {i: pulp.LpVariable(f"rq{i}", cat="Binary") for i in idx}
    st = {f: {i: pulp.LpVariable(f"rs{f}_{i}", cat="Binary") for i in idx} for f in rem}
    cap = {f: {i: pulp.LpVariable(f"rc{f}_{i}", cat="Binary") for i in idx} for f in rem}
    # bench = in squad AND not starting, as an expression (st <= sq below makes it 0/1; 15 - 11 = 4)
    bn = {f: {i: sq[i] - st[f][i] for i in idx} for f in rem}

    obj = []
    for f in rem:
        col = d[fcols[f]]
        wf = w[f]
        outfield = [i for i in idx if d.loc[i, "Position"] != "GK"]
        for i in idx:
            obj.append(col[i] * wf * st[f][i])                      # starter
            obj.append(col[i] * wf * cap[f][i])                     # captain doubles the top starter
            if d.loc[i, "Position"] == "GK":
                obj.append(col[i] * wf * gk_bench_weights[f] * bn[f][i])
        obj += _bench_slot_objective(prob, col, bn[f], outfield, wf, bench_slot_weights[f], f"r{g}_{f}")
    prob += pulp.lpSum(obj)

    prob += pulp.lpSum(sq.values()) == 15
    prob += pulp.lpSum(d.loc[i, "Cost"] * sq[i] for i in idx) <= budget
    for pos, n in _TC_SQUAD.items():
        prob += pulp.lpSum(sq[i] for i in idx if d.loc[i, "Position"] == pos) == n
    for team in d.loc[idx, "Team"].dropna().unique():
        tt = [i for i in idx if d.loc[i, "Team"] == team]
        prob += pulp.lpSum(sq[i] for i in tt) <= 3
        defo = [i for i in tt if d.loc[i, "Position"] in ("GK", "DEF")]
        if defo:
            prob += pulp.lpSum(sq[i] for i in defo) <= max_def_per_team
    if max_transfers < 15:
        prob += pulp.lpSum(sq[i] for i in idx if i in cur) >= max(0, 15 - max_transfers)
    for i in (force_out or []):
        if i in sq:
            prob += sq[i] == 0
    for i in (force_in or []):
        if i in sq:
            prob += sq[i] == 1
    for ex in (exclude or []):                                       # no repeat of an already-listed squad
        ex_in = [i for i in ex if i in sq]
        if len(ex_in) == 15:
            prob += pulp.lpSum(sq[i] for i in ex_in) <= 14

    f1_expr = pulp.lpSum(d.loc[i, fcols[g]] * (st[g][i] + cap[g][i]) for i in idx)       # raw, fixture g
    tail_expr = pulp.lpSum(w[f] * d.loc[i, fcols[f]] * (st[f][i] + cap[f][i]) for f in rem[1:] for i in idx)
    if gate and any(gate) and max_transfers > 0:
        base = base_values or _tc_best_squad_rich(d, budget, fcols, w, g, current_idx, 0, bench_slot_weights,
                                                  gk_bench_weights, max_def_per_team, pool_per_pos, _values=True)
        if base is not None:
            min_f1, min_total, min_rem = gate
            base_total, base_f1, base_tail = base
            made = pulp.LpVariable("tc_gate_made", cat="Binary")
            n_in = pulp.lpSum(sq[i] for i in idx if i not in cur)
            prob += n_in >= made
            prob += n_in <= max_transfers * made
            bigM = 1e4
            if min_f1:
                prob += f1_expr - base_f1 >= min_f1 - bigM * (1 - made)
            if min_total:
                prob += pulp.lpSum(obj) - base_total >= min_total - bigM * (1 - made)
            if min_rem and len(rem) > 1:
                prob += tail_expr - base_tail >= min_rem - bigM * (1 - made)

    for f in rem:                                                    # per fixture: XI + captain + bench
        prob += pulp.lpSum(st[f].values()) == 11
        prob += pulp.lpSum(cap[f].values()) == 1
        for pos, mn in _TC_XI_MIN.items():
            pl = [i for i in idx if d.loc[i, "Position"] == pos]
            prob += pulp.lpSum(st[f][i] for i in pl) >= mn
            prob += pulp.lpSum(st[f][i] for i in pl) <= _TC_XI_MAX[pos]
        for i in idx:
            prob += st[f][i] <= sq[i]
            prob += cap[f][i] <= st[f][i]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None
    if _values:                                     # (weighted total incl bench, raw fixture-g XI+cap, weighted tail)
        return pulp.value(prob.objective), pulp.value(f1_expr), pulp.value(tail_expr)
    chosen = {i for i in idx if sq[i].value() > 0.5}
    if gate and any(gate) and chosen == cur:        # the gate held: no move clears it this step
        return None
    return chosen


def transfer_timing_check(excel_file, current_team_names, lookahead_gws, additional_budget=0.0,
                          free_transfers=1, max_per_gw=3, max_ft=5,
                          bench_slot_weights=None, gk_bench_weights=None, max_def_per_team=2,
                          num_fixtures=None, ownership_weights=None, reliability_weights=None,
                          min_f1_gain=0.0, min_total_gain=0.0, min_remaining_gain=0.0,
                          lookahead_solutions=1, force_exclude_players=None, force_include_players=None,
                          min_rebuy_gap=4):
    """Transfer PLAN valued over the FULL 8-fixture horizon, where `lookahead_gws` only bounds WHEN
    transfers may be made (the timing window), NOT the evaluation window. It decides how many transfers
    to make each GW in F1..F{lookahead_gws} (0..max_per_gw, free-transfer accrual +1/GW capped at
    max_ft); the squad then evolves and is scored across ALL of F1..F8 (ownership x reliability weights).

    This is the key point: a myopic swap (sell a premium to dodge one bad fixture) LOSES that player's
    value across the rest of the horizon, so the full-horizon value rejects it — it only reorders WHEN
    you transfer, not who you'd never sell. Answers "use my free transfer now or bank it?" by searching
    every feasible plan and reporting THIS GW's optimal move count. lookahead_gws < 2 is a NO-OP (off).
    Squad SELECTION and SCORING both use the main optimiser's realistic per-fixture objective —
    best XI, captain doubled, bench-slot weights (via _tc_best_squad_rich) — so the plan can't pick
    a player its own scoring grades differently (the old flat-column selector was captaincy/bench-
    blind). Rolling — re-run each week, robust to forced (injury) transfers.

    The main run's min-gain gate (min_f1_gain / min_total_gain / min_remaining_gain) applies to every
    step's move, measured against the squad that step starts from — so the plan can't bring a player
    in this week only for him to sit on the bench (that move waits for the week he'd start).

    `lookahead_solutions` = N > 1 also lists the TOP-N DISTINCT multi-week plans: this week's move is
    branched into its N best alternatives per transfer count (each excluding the squads already found),
    every branch is then planned forward (best move per count each later GW), and the N highest-value
    distinct plans are printed in one table with their moves per GW, free transfers left and bank.

    `force_exclude_players` / `force_include_players` (the main run's lists) bind every TRANSFER step:
    an excluded player is never bought (and an owned one is sold whenever a step transfers), an
    included one is in every squad a transfer step picks. A no-transfer step keeps the squad as it is.

    No short-term churn (`min_rebuy_gap`, default 4 GWs): a player the plan sells can't be bought back,
    and a player it buys can't be sold again, until that many GWs later. The ban only removes those
    plans - every other plan (incl. never making the sale) is still scored, so the best of the rest
    wins. A buy-back after the gap costs his MARKET price, not the sell price the squad had him at.
    (2026-12-11: it sold Rogers to keep Mbeumo for one fixture, then swapped them back next GW.)"""
    K = int(lookahead_gws)
    if K < 2:
        return                                                          # =1 (or less) -> off
    # Same horizon and weight lists as the main run (falls back to the module tuples when not passed)
    N = int(num_fixtures or len(OWNERSHIP_WEIGHTS))                      # FULL horizon
    K = min(K, N)                                                        # transfers allowed only in GWs 0..K-1
    w = combine_fixture_weights(ownership_weights, reliability_weights, num_fixtures=N)
    bsw = _normalise_slot_weights(bench_slot_weights or BENCH_SLOT_WEIGHTS, N)   # (s1,s2,s3) per fixture
    gkbw = list(gk_bench_weights or [0.05] * N)[:N]
    gkbw += [gkbw[-1] if gkbw else 0.05] * (N - len(gkbw))              # pad short lists
    fcols = [f"F{f} XP" for f in range(1, N + 1)]
    df = pd.read_csv(excel_file)
    market = pd.to_numeric(df["Cost"], errors="coerce").copy()          # buy-back price for a sold owner (copy: apply_sell_prices edits Cost in place)
    apply_sell_prices(df, current_team_names, _purchase_csv(excel_file), quiet=True)
    d = df[["Player Name", "Position", "Team", "Cost"] + fcols].copy()
    gap = max(1, int(min_rebuy_gap or 1))
    for c in fcols:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    for g in range(K):                                                  # a GW-g move is kept for F{g+1}..F8
        d[f"_obj{g}"] = sum(w[i] * d[fcols[i]] for i in range(g, N))
    gate = (min_f1_gain, min_total_gain, min_remaining_gain)

    def _resolve(names):
        out = []
        for nm in names or []:
            hit = d.index[d["Player Name"].str.strip() == nm.strip()]
            if len(hit) == 0:
                hit = d.index[d["Player Name"].str.contains(nm.strip(), case=False, na=False, regex=False)]
            if len(hit):
                out.append(hit[0])
            else:
                print(f"  (timing plan: force player not found: {nm})")
        return out
    f_in, f_out = _resolve(force_include_players), _resolve(force_exclude_players)
    owned = {n.strip() for n in current_team_names}
    cur = frozenset(d.index[d["Player Name"].isin(owned)].tolist())
    if len(cur) != len(owned):
        missing = sorted(owned - set(d.loc[list(cur), "Player Name"]))
        raise SystemExit(f"timing plan: owned players not in the master: {missing}")
    budget = float(d.loc[list(cur), "Cost"].sum()) + additional_budget

    def gw_xp(squad, f):                          # per-fixture value: (XI + captain) for display, +bench for objective
        xi, bench, captain = pure_xp_lineup(list(squad), d, fcols[f])
        xicap = float(d.loc[list(xi), fcols[f]].sum()) + float(d.loc[captain, fcols[f]])
        rich = xicap + bench_points_for_fixture(d, bench, fcols[f], bsw[f], gkbw[f])
        return xicap, rich

    def moves(squad, base):
        return ([d.loc[i, "Player Name"] for i in base if i not in squad],
                [d.loc[i, "Player Name"] for i in squad if i not in base])

    best_by_t0 = {}                               # this-GW transfer count -> best plan starting with it
    S = max(1, int(lookahead_solutions or 1))
    leaves = []                                   # every complete plan (for the top-N table)
    _solve_cache, _base_cache = {}, {}
    found_now = [cur]                             # this-GW squads already listed (top-N alternatives)

    def _locks(g, sold, bought):                  # (no-buy, must-keep, re-priced) at step g under the gap
        no_buy = frozenset(i for i, s in sold if g - s < gap)
        keep = frozenset(i for i, s in bought if g - s < gap)
        repriced = frozenset(i for i, s in sold if g - s >= gap and i in cur)
        return no_buy, keep, repriced

    def _priced(repriced):
        if not repriced:
            return d
        dd = d.copy()
        dd.loc[list(repriced), "Cost"] = market.loc[list(repriced)].values
        return dd

    def best_squad(squad, g, t, exclude=(), sold=frozenset(), bought=frozenset()):
        no_buy, keep, repriced = _locks(g, sold, bought)
        key = (squad, g, t, exclude, no_buy, keep, repriced)
        if key not in _solve_cache:
            dd = _priced(repriced)
            base = None
            if any(gate):
                if (squad, g) not in _base_cache:
                    _base_cache[(squad, g)] = _tc_best_squad_rich(d, budget, fcols, w, g, list(squad), 0, bsw,
                                                                  gkbw, max_def_per_team, _values=True)
                base = _base_cache[(squad, g)]
            _solve_cache[key] = _tc_best_squad_rich(dd, budget, fcols, w, g, list(squad), t, bsw, gkbw,
                                                    max_def_per_team, gate=gate, exclude=list(exclude),
                                                    base_values=base, force_in=list(f_in) + sorted(keep),
                                                    force_out=list(f_out) + sorted(no_buy))
        return _solve_cache[key]

    def search(squad, g, ft, wacc, plan, raw, sold=frozenset(), bought=frozenset()):
        # sold / bought = {(player, step)} this plan already moved; min_rebuy_gap blocks a quick buy-back
        # or re-sale (churn that spends a transfer to dodge one fixture)
        if g == K:                                                      # no more transfers; squad is final
            wtotal = wacc + sum(w[f] * gw_xp(squad, f)[1] for f in range(K, N))   # tail F{K+1}..F8, rich value
            t0 = plan[0][0]
            if t0 not in best_by_t0 or wtotal > best_by_t0[t0]["wtotal"]:
                best_by_t0[t0] = {"wtotal": wtotal, "plan": list(plan), "raw": list(raw)}
            rebought = {i for i, _ in sold if i in squad and i in cur}
            spent = float(d.loc[list(squad), "Cost"].sum()) + float((market.loc[list(rebought)]
                                                                      - d.loc[list(rebought), "Cost"]).sum())
            leaves.append({"wtotal": wtotal, "plan": list(plan), "raw": list(raw), "ft": ft, "squad": squad,
                           "bank": budget - spent})
            return
        for t in range(0, min(ft, max_per_gw) + 1):                    # transfers this GW
            if t == 0:
                options = [(squad, ([], []))]
            else:                                                       # captaincy+bench-aware squad, <= t transfers
                options = []
                sq = best_squad(squad, g, t, (), sold, bought)          # the best (unchanged behaviour)
                if sq is not None:
                    options.append(frozenset(sq))
                    if g == 0 and frozenset(sq) not in found_now:
                        found_now.append(frozenset(sq))
                if g == 0 and S > 1:                                    # next-best DISTINCT this-GW moves
                    for _ in range(S - 1):
                        alt = best_squad(squad, g, t, tuple(found_now), sold, bought)
                        if alt is None:
                            break
                        found_now.append(frozenset(alt))
                        options.append(frozenset(alt))
                options = [(o, moves(o, squad)) for o in options]
            for sq_t, mv in options:
                xc, rich = gw_xp(sq_t, g)                               # fixture index g, post-transfer squad
                used = len(mv[0])                                       # FTs actually spent (a <=t squad may use fewer)
                search(sq_t, g + 1, min(ft - used + 1, max_ft), wacc + w[g] * rich, plan + [(t, mv)], raw + [xc],
                       sold | {(i, g) for i in squad - sq_t}, bought | {(i, g) for i in sq_t - squad})

    search(cur, 0, free_transfers, 0.0, [], [])
    if not best_by_t0:
        print("\nTransfer-timing check: infeasible (skipped).")
        return

    best_t0 = max(best_by_t0, key=lambda k: best_by_t0[k]["wtotal"])
    # Pure do-nothing baseline: hold the current squad across ALL F1..FN, zero transfers anywhere
    # (distinct from "BANK (hold now)", which holds F1 but still makes its best GW+1 move).
    hold_all = sum(w[f] * gw_xp(cur, f)[1] for f in range(N))
    hr0 = gw_xp(cur, 0)[0]
    hr1 = gw_xp(cur, 1)[0] if N > 1 else 0.0
    print(f"\n{'=' * 66}\nTransfer-timing plan — value over FULL F1..F{N}, transfers within F1..F{K} "
          f"(start {free_transfers} FT, <= {max_per_gw}/GW, cap {max_ft}):")
    if f_out or f_in:
        print(f"  (force exclude: {', '.join(d.loc[f_out, 'Player Name']) or '-'}; "
              f"force include: {', '.join(d.loc[f_in, 'Player Name']) or '-'})")
    if any(gate):
        print(f"  (each move must clear the min-gain gate: GW XI +{min_f1_gain}, tail +{min_remaining_gain}, "
              f"total +{min_total_gain})")
    print(f"  {'HOLD ALL (0/0)':<16} F1 XP {hr0:6.2f}   F2 XP {hr1:6.2f}   "
          f"{N}-fixture value {hold_all:7.2f}   (no transfers anywhere in F1..F{K})")
    for t0 in sorted(best_by_t0):
        rec = best_by_t0[t0]
        raw = rec["raw"]
        label = "BANK (hold now)" if t0 == 0 else f"MOVE ({t0} now)"
        star = "  <-- best" if t0 == best_t0 else ""
        print(f"  {label:<16} F1 XP {raw[0]:6.2f}   F2 XP {raw[1]:6.2f}   "
              f"{N}-fixture value {rec['wtotal']:7.2f}{star}")
        for g, (t, (out, inn)) in enumerate(rec["plan"]):
            if t and (out or inn):                     # skip a spent-but-empty transfer slot (no players moved)
                tag = "now" if g == 0 else f"GW+{g}"
                print(f"       {tag:<6} {', '.join(out)} -> {', '.join(inn)}")
    verdict = ("BANK your free transfer this GW" if best_t0 == 0
               else f"MAKE {best_t0} transfer{'s' if best_t0 > 1 else ''} this GW")
    print(f"  -> {verdict}\n{'=' * 66}")
    if S > 1:
        _print_top_plans(leaves, S, d, budget, hold_all, K, N, free_transfers)


def _top_plans(leaves, n):
    """The n highest-value DISTINCT plans (distinct = different players moved in some GW)."""
    seen, top = set(), []
    for rec in sorted(leaves, key=lambda r: -r["wtotal"]):
        sig = tuple((g, tuple(sorted(o)), tuple(sorted(i))) for g, (t, (o, i)) in enumerate(rec["plan"]) if o or i)
        if sig in seen:
            continue
        seen.add(sig)
        top.append(rec)
        if len(top) == n:
            break
    return top


def _print_top_plans(leaves, n, d, budget, hold_all, K, N, free_transfers):
    """Clean table of the top-n distinct multi-week plans: value, moves per GW, FTs left, bank."""
    top = _top_plans(leaves, n)
    tags = ["now"] + [f"GW+{g}" for g in range(1, K)]
    width = 100
    print(f"\n{'=' * width}\nTOP {len(top)} LOOKAHEAD PLANS - value over F1..F{N} (weighted, incl bench), "
          f"transfers {tags[0]}..{tags[-1]}, start {free_transfers} FT\n{'=' * width}")
    print(f" {'#':>2}  {'Value':>7}  {'vs hold':>7}  {'Moves':>5}  {'FT after':>8}  {'Bank':>6}   "
          + "  ".join(f"{t + ' XP':>9}" for t in tags))
    print("-" * width)
    for k, rec in enumerate(top, 1):
        n_moves = sum(len(o) for _, (o, _) in rec["plan"])
        bank = rec.get("bank", budget - float(d.loc[list(rec["squad"]), "Cost"].sum()))
        print(f" {k:>2}  {rec['wtotal']:7.2f}  {rec['wtotal'] - hold_all:+7.2f}  {n_moves:>5}  {rec['ft']:>8}  "
              f"£{bank:4.1f}m   " + "  ".join(f"{x:9.2f}" for x in rec["raw"]))
        for g, (t, (out, inn)) in enumerate(rec["plan"]):
            if out or inn:
                print(f"       {tags[g]:<6} {', '.join(out)} -> {', '.join(inn)}")
        if not n_moves:
            print("       (no transfers - bank everything)")
        print()
    print("=" * width)


def _normalise_slot_weights(spec, num_fixtures):
    """Accept one (s1, s2, s3) triple applied to every fixture, or a per-fixture list
    of triples (e.g. [(1, 1, 1)] + [(0.3, 0.1, 0.05)] * 7 for a GW1 Bench Boost).
    A short per-fixture list is padded by repeating its last triple."""
    spec = list(spec)
    if spec and isinstance(spec[0], (int, float)):
        return [tuple(spec)] * num_fixtures
    per_fixture = [tuple(t) for t in spec][:num_fixtures]
    if per_fixture and len(per_fixture) < num_fixtures:
        per_fixture += [per_fixture[-1]] * (num_fixtures - len(per_fixture))
    return per_fixture


def _bench_slot_objective(prob, xp, bench_f, outfield_indices, weight, slot_weights, tag):
    """Objective terms pricing the outfield bench by sub order (slot 1 > 2 > 3).

    Sum-of-top-k encoding: every benched outfielder earns the slot-3 weight, the best
    two additionally earn (slot2 - slot3), and the best one (slot1 - slot2). The
    continuous helper variables are driven onto the highest-XP bench players by the
    maximisation itself, so no explicit ordering constraints are needed.
    """
    w1, w2, w3 = slot_weights
    assert w1 >= w2 >= w3 >= 0, "bench slot weights must be decreasing and non-negative"
    terms = [xp[i] * weight * w3 * bench_f[i] for i in outfield_indices]
    top1 = {i: pulp.LpVariable(f"bslot1_{tag}_{i}", lowBound=0, upBound=1) for i in outfield_indices}
    top2 = {i: pulp.LpVariable(f"bslot2_{tag}_{i}", lowBound=0, upBound=1) for i in outfield_indices}
    for i in outfield_indices:
        prob += top1[i] <= bench_f[i]
        prob += top2[i] <= bench_f[i]
    prob += pulp.lpSum(top1.values()) <= 1
    prob += pulp.lpSum(top2.values()) <= 2
    terms += [xp[i] * weight * (w1 - w2) * top1[i] for i in outfield_indices]
    terms += [xp[i] * weight * (w2 - w3) * top2[i] for i in outfield_indices]
    return terms


def bench_points_for_fixture(df, bench_indices, fixture_col, bench_slot_weights, gk_bench_weight):
    """Weighted bench value for one fixture: outfielders priced by sub order
    (best XP = slot 1), the backup GK priced separately."""
    gks = [i for i in bench_indices if df.loc[i, 'Position'] == 'GK']
    outfield = sorted((i for i in bench_indices if df.loc[i, 'Position'] != 'GK'),
                      key=lambda i: df.loc[i, fixture_col], reverse=True)
    total = sum(df.loc[i, fixture_col] * gk_bench_weight for i in gks)
    total += sum(df.loc[i, fixture_col] * w for i, w in zip(outfield, bench_slot_weights))
    return total


# Chance a player plays ZERO minutes (the only case where FPL hands the armband to the vice), as a
# function of his start chance s: max(FLOOR, SHARE x (1 - s)). Measured 2026-12-10 on 2026-27 GW1-13
# (3,739 archived F1 starts vs FPL minutes): a non-starter comes off the bench ~57% of the time, so only
# ~43% of non-starts are zero-minute games (ratio .35-.48 across start bands); nailed starters still
# miss ~3% (late knocks). The old rule counted every non-start as zero minutes, which over-rewarded
# rotation-risk captains (GW14: Mbeumo at 91% out-scored Tavernier at 96% on cover alone).
ZERO_MIN_SHARE = 0.43
ZERO_MIN_FLOOR = 0.03


def _miss_chance(df, fixture):
    """Chance each player plays 0 minutes in `fixture`: max(ZERO_MIN_FLOOR, ZERO_MIN_SHARE x
    (1 - '{fixture} Start')). 0 when the column is absent (e.g. a legacy workbook), which reduces
    vice-captain cover to the old XP-only captaincy."""
    col = f'{fixture} Start'
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    not_start = (1.0 - pd.to_numeric(df[col], errors='coerce').fillna(1.0)).clip(0.0, 1.0)
    return (ZERO_MIN_SHARE * not_start).clip(lower=ZERO_MIN_FLOOR, upper=1.0)


def lineup_col(df, fixture):
    """XP column used to PICK the XI, bench order and captain for `fixture`. For F1 that is the unadjusted
    'F1 XP Raw' when the pipeline applied fixture risk (inputs/fixture_risk.csv): postponement-risk players
    start as normal and autosub covers a call-off; transfers/squad choice still use the adjusted 'F1 XP'."""
    return "F1 XP Raw" if fixture == "F1" and "F1 XP Raw" in df.columns else f"{fixture} XP"


def captain_and_vice(xi, df, fixture, cover=True, col=None):
    """Captain, vice-captain and the vice's expected armband points for a fixed XI.

    FPL doubles the vice-captain when the captain plays 0 minutes. A captain's XP already
    shrinks for his chance of not starting, so the armband's real value is
    captain XP + (chance he plays 0 minutes, _miss_chance) x vice XP, with the vice = best other starter.
    Pick the captain maximising that (cover=False -> plain max XP, the old rule). Treats the
    two players' availability as independent. Returns (captain, vice, cover_points)."""
    col = col or lineup_col(df, fixture)
    xp = {i: float(df.loc[i, col]) for i in xi}
    miss = _miss_chance(df, fixture) if cover else None
    best = None
    for c in xi:
        others = [v for v in xi if v != c]
        vice = max(others, key=xp.get) if others else None
        bonus = float(miss[c]) * xp[vice] if (cover and vice is not None) else 0.0
        if best is None or xp[c] + bonus > best[0] + 1e-12:
            best = (xp[c] + bonus, c, vice, bonus)
    return best[1], best[2], best[3]


VICE_CANDIDATES = 40     # per fixture, only the top-40 by XP can earn vice-captain cover as captain


def _vice_cover_expr(prob, xp, miss, captain_f, starting_f, indices, tag, max_captains=VICE_CANDIDATES):
    """LP expression (UNWEIGHTED) for the vice-captain's expected armband points in one fixture:
    sum over c of captain_c x miss_c x (best non-captain starter's XP).

    Linear form: z = the vice's XP (continuous vice_i <= start_i - captain_i, sum <= 1; the
    maximisation puts it on the best other starter); w_c = z when c captains, else 0
    (w_c <= z, w_c <= M x captain_c). Only players with a real chance of not starting, among
    the fixture's top `max_captains` by XP, get a w_c - nobody else is ever captain, and a
    captain without one just earns no cover (conservative, never inflated). None if no one
    qualifies."""
    pos_xp = [i for i in indices if xp[i] > 0]
    cand = [i for i in sorted(pos_xp, key=lambda i: -xp[i])[:max_captains] if miss[i] > 1e-6]
    if not cand:
        return None
    M = float(max(xp[i] for i in pos_xp))
    vice = {i: pulp.LpVariable(f"vc_{tag}_{i}", lowBound=0, upBound=1) for i in pos_xp}
    for i in pos_xp:
        prob += vice[i] <= starting_f[i] - captain_f[i]
    prob += pulp.lpSum(vice.values()) <= 1
    z = pulp.LpVariable(f"vcz_{tag}", lowBound=0, upBound=M)
    prob += z <= pulp.lpSum(xp[i] * vice[i] for i in pos_xp)
    terms = []
    for c in cand:
        w = pulp.LpVariable(f"vcw_{tag}_{c}", lowBound=0, upBound=M)
        prob += w <= M * captain_f[c]
        prob += w <= z
        terms.append(float(miss[c]) * w)
    return pulp.lpSum(terms)


def pure_xp_lineup(squad_indices, df, fixture_col, vice_cover=True, raw_pick=True):
    """Max-XP legal XI, bench, and captain for one fixture, chosen PURELY on expected points
    from a fixed 15-man squad. Applied after the squad is decided so the ownership tie-break
    only ever shapes transfers/squad selection -- never who you field. Formation: 1 GK,
    3-5 DEF, 2-5 MID, 1-3 FWD; bench outfielders fall out by XP too. The captain includes
    vice-captain cover (captain_and_vice) unless vice_cover=False.
    """
    fixture = fixture_col[:-len(' XP')]
    if raw_pick:
        fixture_col = lineup_col(df, fixture)      # unadjusted F1 XP when fixture risk is active
    pos = {k: [] for k in ('GK', 'DEF', 'MID', 'FWD')}
    for i in squad_indices:
        pos[df.loc[i, 'Position']].append(i)
    for k in pos:
        pos[k].sort(key=lambda i: df.loc[i, fixture_col], reverse=True)
    xi = pos['GK'][:1] + pos['DEF'][:3] + pos['MID'][:2] + pos['FWD'][:1]
    rest = pos['DEF'][3:5] + pos['MID'][2:5] + pos['FWD'][1:3]
    rest.sort(key=lambda i: df.loc[i, fixture_col], reverse=True)
    xi += rest[:4]
    xi_set = set(xi)
    bench = [i for i in squad_indices if i not in xi_set]
    captain, _, _ = captain_and_vice(xi, df, fixture, cover=vice_cover, col=fixture_col)
    return xi, bench, captain


def calculate_optimised_baseline(df, current_team_indices, fixtures, weights, bench_slot_weights, gk_bench_weights,
                                 vice_captain_cover=True):
    """
    Calculate the optimal baseline score for the current squad by running a mini-optimizer.
    This simulates dynamic lineup selection across fixtures without any transfers.
    Captaincy includes vice-captain cover (captain_and_vice) unless vice_captain_cover=False,
    matching the main optimiser so transfer gains compare like with like.

    Parameters:
    - bench_slot_weights: (slot1, slot2, slot3) outfield bench weights by sub order,
      or a per-fixture list of such triples
    - gk_bench_weights: array of GK bench weights for each fixture

    Returns: (total_weighted_points, total_starting_xi_points, f1_squad_total, f1_starting_xi_total)
    """
    bench_slot_weights = _normalise_slot_weights(bench_slot_weights, len(fixtures))
    # Create a mini optimization problem for just lineup selection
    prob = pulp.LpProblem("Baseline_Lineup_Optimization", pulp.LpMaximize)

    # Decision variables - only for current squad players
    # Weekly starting XI
    starting_vars = {}
    for fixture in fixtures:
        starting_vars[fixture] = {}
        for i in current_team_indices:
            starting_vars[fixture][i] = pulp.LpVariable(f"base_start_{fixture}_{i}", cat='Binary')

    # Weekly captains
    captain_vars = {}
    for fixture in fixtures:
        captain_vars[fixture] = {}
        for i in current_team_indices:
            captain_vars[fixture][i] = pulp.LpVariable(f"base_cap_{fixture}_{i}", cat='Binary')

    # Bench players: the squad is fixed, so bench = not starting (an expression, not a variable;
    # 15 - 11 starters leaves exactly 4)
    bench_vars = {fixture: {i: 1 - starting_vars[fixture][i] for i in current_team_indices}
                  for fixture in fixtures}

    # Objective: maximize weighted points
    objective_terms = []
    for i, fixture in enumerate(fixtures):
        fixture_col = f'{fixture} XP'
        weight = weights[i]
        gk_bench_weight = gk_bench_weights[i]

        for player_idx in current_team_indices:
            # Starting points
            objective_terms.append(df.loc[player_idx, fixture_col] * weight * starting_vars[fixture][player_idx])
            # Captain bonus
            objective_terms.append(df.loc[player_idx, fixture_col] * weight * captain_vars[fixture][player_idx])
            # GK bench value (outfield bench is priced by sub order below)
            if df.loc[player_idx, 'Position'] == 'GK':
                objective_terms.append(
                    df.loc[player_idx, fixture_col] * weight * gk_bench_weight * bench_vars[fixture][player_idx])

        outfield = [p for p in current_team_indices if df.loc[p, 'Position'] != 'GK']
        objective_terms.extend(_bench_slot_objective(
            prob, df[fixture_col], bench_vars[fixture], outfield, weight,
            bench_slot_weights[i], f"base_{fixture}"))

        if vice_captain_cover:
            cover = _vice_cover_expr(prob, df[fixture_col].fillna(0.0), _miss_chance(df, fixture),
                                     captain_vars[fixture], starting_vars[fixture],
                                     current_team_indices, f"base_{fixture}")
            if cover is not None:
                objective_terms.append(weight * cover)

    prob += pulp.lpSum(objective_terms)

    # Constraints
    starting_position_requirements = {'GK': 1, 'DEF': 3, 'MID': 2, 'FWD': 1}

    for fixture in fixtures:
        # Exactly 11 starters
        prob += pulp.lpSum([starting_vars[fixture][i] for i in current_team_indices]) == 11

        # Position requirements (minimum)
        for position, min_count in starting_position_requirements.items():
            position_players = [i for i in current_team_indices if df.loc[i, 'Position'] == position]
            prob += pulp.lpSum([starting_vars[fixture][i] for i in position_players]) >= min_count

        # Maximum position constraints
        gk_players = [i for i in current_team_indices if df.loc[i, 'Position'] == 'GK']
        def_players = [i for i in current_team_indices if df.loc[i, 'Position'] == 'DEF']
        mid_players = [i for i in current_team_indices if df.loc[i, 'Position'] == 'MID']
        fwd_players = [i for i in current_team_indices if df.loc[i, 'Position'] == 'FWD']

        prob += pulp.lpSum([starting_vars[fixture][i] for i in gk_players]) <= 1
        prob += pulp.lpSum([starting_vars[fixture][i] for i in def_players]) <= 5
        prob += pulp.lpSum([starting_vars[fixture][i] for i in mid_players]) <= 5
        prob += pulp.lpSum([starting_vars[fixture][i] for i in fwd_players]) <= 3

        # Exactly 1 captain
        prob += pulp.lpSum([captain_vars[fixture][i] for i in current_team_indices]) == 1

        # Captain must be a starter
        for i in current_team_indices:
            prob += captain_vars[fixture][i] <= starting_vars[fixture][i]

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != pulp.LpStatusOptimal:
        print("Warning: Baseline optimizer failed, using simple calculation")
        return None

    # Extract results
    total_starting_points = 0
    total_captain_points = 0
    total_bench_points = 0

    f1_starting = 0
    f1_captain = 0
    f1_bench = 0

    for i, fixture in enumerate(fixtures):
        fixture_col = f'{fixture} XP'
        weight = weights[i]

        for player_idx in current_team_indices:
            if (starting_vars[fixture][player_idx].varValue or 0) > 0.5:
                total_starting_points += df.loc[player_idx, fixture_col] * weight
                if i == 0:  # F1
                    f1_starting += df.loc[player_idx, fixture_col]

            if (captain_vars[fixture][player_idx].varValue or 0) > 0.5:
                total_captain_points += df.loc[player_idx, fixture_col] * weight
                if i == 0:  # F1
                    f1_captain += df.loc[player_idx, fixture_col]

        if vice_captain_cover:           # the vice's armband share, for the LP's own captain
            xi = [p for p in current_team_indices if (starting_vars[fixture][p].varValue or 0) > 0.5]
            cap = next((p for p in current_team_indices if (captain_vars[fixture][p].varValue or 0) > 0.5), None)
            if cap is not None and len(xi) > 1:
                vice_xp = max(df.loc[p, fixture_col] for p in xi if p != cap)
                cover_pts = float(_miss_chance(df, fixture)[cap]) * vice_xp
                total_captain_points += cover_pts * weight
                if i == 0:
                    f1_captain += cover_pts

        bench_idx = [p for p in current_team_indices if (starting_vars[fixture][p].varValue or 0) < 0.5]
        fixture_bench_points = bench_points_for_fixture(
            df, bench_idx, fixture_col, bench_slot_weights[i], gk_bench_weights[i])
        total_bench_points += fixture_bench_points * weight
        if i == 0:  # F1
            f1_bench = fixture_bench_points

    total_squad_weighted = total_starting_points + total_captain_points + total_bench_points
    total_starting_xi_weighted = total_starting_points + total_captain_points

    f1_squad_total = f1_starting + f1_captain + f1_bench
    f1_starting_xi_total = f1_starting + f1_captain

    return total_squad_weighted, total_starting_xi_weighted, f1_squad_total, f1_starting_xi_total


def _greedy_baseline(df, current_team_indices, fixtures, weights, bench_slot_weights, gk_bench_weights,
                     vice_captain_cover=True):
    """Fallback for calculate_optimised_baseline (only if its LP fails, e.g. a squad that can't field
    a legal XI): best XI per fixture by XP, cover-aware captain, bench by sub order. Same 4-tuple."""
    print("Warning: baseline optimiser failed - using the fixture-by-fixture fallback")
    tot = start = f1_sq = f1_st = 0.0
    for k, f in enumerate(fixtures):
        col = f'{f} XP'
        xi, bench, _ = pure_xp_lineup(current_team_indices, df, col, vice_cover=vice_captain_cover, raw_pick=False)
        st = sum(df.loc[i, col] for i in xi)
        if xi:
            cap, _, cover = captain_and_vice(xi, df, f, cover=vice_captain_cover, col=col)
            st += df.loc[cap, col] + cover
        sq = st + bench_points_for_fixture(df, bench, col, bench_slot_weights[k], gk_bench_weights[k])
        tot += sq * weights[k]
        start += st * weights[k]
        if k == 0:
            f1_sq, f1_st = sq, st
    return tot, start, f1_sq, f1_st


def optimise_transfers_multi(excel_file, current_team_names, max_transfers=2, num_fixtures=5,
                             fixture_weights=None, players_sheet='Players',
                             additional_budget=0.0, bench_slot_weights=None, gk_bench_weights=None,
                             force_exclude_players=None, num_solutions=3, max_defensive_players_per_team=3,
                             force_include_players=None, tie_breaker=None,
                             tie_break_mode='differential', xp_tolerance=0.5, ownership_league=None,
                             value_weight=0.0,
                             plan_bench_boost=False, plan_triple_captain=False,
                             min_f1_gain=0.0, min_total_gain=0.0, min_remaining_gain=0.0,
                             wildcard_f1=False, vice_captain_cover=True, prune_dominated=True):

    weights = fixture_weights[:num_fixtures]
    gk_bench_weights = gk_bench_weights[:num_fixtures]
    bench_slot_weights = _normalise_slot_weights(bench_slot_weights, num_fixtures)

    # Handle forced transfers
    if force_exclude_players is None:
        force_exclude_players = []
    if force_include_players is None:
        force_include_players = []

    # (Core params — transfers/fixtures/weights/budget/bench/GK/max-def — are echoed once by the
    # outer header; only the settings unique to this call are printed here to avoid duplication.)
    if value_weight:
        print(f"Value preference: {value_weight:.2f} weighted XP per £1.0m of squad value "
              f"(accepts {value_weight * 0.1:.2f} lower XP per £0.1m saved)")
    if force_exclude_players:
        print(f"Force EXCLUDE (must NOT be in squad): {force_exclude_players}")
    if force_include_players:
        print(f"Force INCLUDE (must be in squad): {force_include_players}")

    # Load player data
    df = load_sheet(excel_file, players_sheet)
    df.columns = df.columns.str.strip()
    apply_dgw_adjustment(df)  # TEMPORARY
    _xp_cols = [c for c in df.columns if c.startswith('F') and c.endswith(' XP')]
    df[_xp_cols] = df[_xp_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)   # a NaN XP would poison the LP
    apply_sell_prices(df, current_team_names, _purchase_csv(excel_file), quiet=True)

    # Define fixture columns and fixtures
    fixtures = [f'F{i + 1}' for i in range(num_fixtures)]
    fixture_columns = [f'{fixture} XP' for fixture in fixtures]

    # Calculate weighted total XP
    df['Weighted_Total_XP'] = 0
    for i, fixture_col in enumerate(fixture_columns):
        weight = weights[i]
        df['Weighted_Total_XP'] += df[fixture_col] * weight

    # Clean the pool before optimising: collapse the interchangeable non-playing backup keepers
    # to one generic option so near-optimal solutions differ in choices that actually matter
    # rather than in the bench-GK warm body.
    df, generic_slots = collapse_fungible_bench(df, current_team_names, fixture_columns)
    df = df.reset_index(drop=True)

    # Ownership for the optional two-stage tie-break: when many squads score ~the same XP,
    # break the tie by ownership (differential = favour low-owned, template = favour high).
    if tie_breaker == 'ownership':
        own, src = (load_league_ownership(ownership_league) if ownership_league else ({}, None))
        if not own:
            own, src = load_ownership(), "global FPL ownership"
        df['_ownership'] = df['Player Name'].map(own).fillna(0.0)
        print(f"Tie-break: {tie_break_mode} by {src}, within {xp_tolerance:.2f} XP of optimal "
              f"(counted over the whole 15-man squad)")

    # Identify current team players in database
    current_team_indices = []
    current_team_cost = 0

    for player_name in current_team_names:
        matches = df[df['Player Name'].str.strip() == player_name.strip()]
        if len(matches) == 0:
            matches = df[df['Player Name'].str.contains(player_name.strip(), case=False, na=False)]

        if len(matches) > 0:
            player_idx = matches.index[0]
            current_team_indices.append(player_idx)
            current_team_cost += df.loc[player_idx, 'Cost']
        else:
            raise SystemExit(f"owned player '{player_name}' is not in the optimiser's player pool - "
                             f"check the master / unavailable_players.csv")

    # Resolve force INCLUDE / EXCLUDE against the finalised pool (NOT just the current team, so you
    # can EXCLUDE a player you don't own or INCLUDE one you already have). These are squad-MEMBERSHIP
    # constraints, not transfers: including an already-owned player costs nothing, excluding an unowned
    # one is a no-op. The ILP's transfer count + budget/position limits still bind, so an impossible
    # ask (e.g. force-in more new players than max_transfers, or an unaffordable pick) simply makes the
    # problem infeasible (no solution) rather than being smuggled in.
    def _resolve_players(names, tag):
        idxs = []
        for nm in names:
            matches = df[df['Player Name'].str.strip() == nm.strip()]
            if len(matches) == 0:
                matches = df[df['Player Name'].str.contains(nm.strip(), case=False, na=False)]
            if len(matches) > 0:
                idxs.append(matches.index[0])
            else:
                print(f"WARNING: force-{tag} player not found in pool (departed/collapsed/typo?): {nm}")
        return idxs
    forced_in_indices = _resolve_players(force_include_players, "include")
    forced_out_indices = _resolve_players(force_exclude_players, "exclude")

    # Drop players the optimiser can provably never pick (find_dominated) - a smaller, faster ILP with
    # the same answer. Off under the ownership tie-break, which can prefer a dominated low-owned pick.
    if prune_dominated and tie_breaker is None:
        pruned = find_dominated(df, fixtures, keep_idx=set(current_team_indices) | set(forced_in_indices),
                                unavailable_idx=forced_out_indices, num_solutions=num_solutions,
                                max_defensive_players_per_team=max_defensive_players_per_team)
        if len(pruned):
            counts = df.loc[pruned.index, 'Position'].value_counts()
            print(f"Pruned {len(pruned)} of {len(df)} players that can never be picked ("
                  + ", ".join(f"{k} {counts.get(k, 0)}" for k in SQUAD_SLOTS) + ")")
            df = df.drop(index=pruned.index)
            remap = {old: new for new, old in enumerate(df.index)}
            df = df.reset_index(drop=True)
            current_team_indices = [remap[i] for i in current_team_indices]
            forced_in_indices = [remap[i] for i in forced_in_indices]
            forced_out_indices = [remap[i] for i in forced_out_indices if i in remap]

    # Calculate total budget available
    total_budget = current_team_cost + additional_budget

    # HOLD baseline (current squad, best XI each fixture, no transfers): identical for every solution,
    # so compute it ONCE - the min-gain gate and the reported improvements both use it.
    gate_base = calculate_optimised_baseline(
        df, current_team_indices, fixtures, weights, bench_slot_weights, gk_bench_weights,
        vice_captain_cover=vice_captain_cover)
    baseline_result = gate_base if gate_base is not None else _greedy_baseline(
        df, current_team_indices, fixtures, weights, bench_slot_weights, gk_bench_weights, vice_captain_cover)

    # Store all solutions
    all_solutions = []
    excluded_transfer_combinations = []
    max_xp = None    # XP ceiling for the two-stage tie-break, found once on the first solve

    # Solve multiple times to get top N solutions
    for solution_num in range(num_solutions):
        print(f"\nSolving for solution #{solution_num + 1}...")

        # Create optimisation problem
        prob = pulp.LpProblem(f"FPL_Transfer_Optimisation_{solution_num}", pulp.LpMaximize)

        # Decision variables
        # 1. Squad selection: binary variable for each player in 15-man squad
        squad_vars = {}
        for i in df.index:
            squad_vars[i] = pulp.LpVariable(f"squad_{i}_{solution_num}", cat='Binary')

        # 2. Weekly starting XI: binary variable for each player starting in each fixture
        starting_vars = {}
        for fixture in fixtures:
            starting_vars[fixture] = {}
            for i in df.index:
                starting_vars[fixture][i] = pulp.LpVariable(f"starting_{fixture}_{i}_{solution_num}", cat='Binary')

        # 3. Weekly captains: binary variable for each player being captain in each fixture
        captain_vars = {}
        for fixture in fixtures:
            captain_vars[fixture] = {}
            for i in df.index:
                captain_vars[fixture][i] = pulp.LpVariable(f"captain_{fixture}_{i}_{solution_num}", cat='Binary')

        # 4. Bench players = in squad but not starting. An expression, not a variable: with
        # starting <= squad (Constraint 12) it is exactly 0/1, and 15 - 11 leaves exactly 4 per fixture
        # - identical to the old bench binaries + their four linking constraints, ~30% fewer binaries.
        bench_vars = {fixture: {i: squad_vars[i] - starting_vars[fixture][i] for i in df.index}
                      for fixture in fixtures}

        # transfer_out_vars: 1 if current player is transferred out, 0 otherwise
        transfer_out_vars = {}
        for i in current_team_indices:
            transfer_out_vars[i] = pulp.LpVariable(f"transfer_out_{i}_{solution_num}", cat='Binary')

        # transfer_in_vars: 1 if new player is transferred in, 0 otherwise
        transfer_in_vars = {}
        for i in df.index:
            if i not in current_team_indices:
                transfer_in_vars[i] = pulp.LpVariable(f"transfer_in_{i}_{solution_num}", cat='Binary')

        # Objective function: maximize total weighted expected points from starting XIs + captain bonuses + bench value
        objective_terms = []

        # Add weighted points from starting players in each fixture
        cover_exprs = {}                       # fixture -> unweighted vice-captain cover (for the gain gate)
        gk_mask = df['Position'] == 'GK'
        outfield_index = [p for p in df.index if not gk_mask[p]]
        for i, fixture in enumerate(fixtures):
            fixture_col = f'{fixture} XP'
            weight = weights[i]
            gk_bench_weight = gk_bench_weights[i]

            for player_idx in df.index:
                # Weighted points from starting players
                objective_terms.append(df.loc[player_idx, fixture_col] * weight * starting_vars[fixture][player_idx])
                # Weighted captain bonus (additional points for captain)
                objective_terms.append(df.loc[player_idx, fixture_col] * weight * captain_vars[fixture][player_idx])

                # GK bench value (outfield bench is priced by sub order below)
                if gk_mask[player_idx]:
                    objective_terms.append(
                        df.loc[player_idx, fixture_col] * weight * gk_bench_weight * bench_vars[fixture][player_idx])

            objective_terms.extend(_bench_slot_objective(
                prob, df[fixture_col], bench_vars[fixture], outfield_index, weight,
                bench_slot_weights[i], f"s{solution_num}_{fixture}"))

            # Vice-captain cover: the vice doubles when the captain doesn't play (captain_and_vice)
            if vice_captain_cover:
                cover = _vice_cover_expr(prob, df[fixture_col].fillna(0.0), _miss_chance(df, fixture),
                                         captain_vars[fixture], starting_vars[fixture],
                                         list(df.index), f"s{solution_num}_{fixture}")
                if cover is not None:
                    cover_exprs[fixture] = cover
                    objective_terms.append(weight * cover)

        xp_expr = pulp.lpSum(objective_terms)
        gate_xp_expr = xp_expr   # XP-only objective (no chip value, no value_weight) - what the min-gain gate
                                 # compares with the hold baseline, which carries neither

        # Chip planning (optional, mainly for wildcard runs): shape the squad partly for the best
        # single-gameweek Bench Boost / Triple Captain it enables in the next `num_fixtures`, valued at
        # RAW (unweighted) per-fixture XP so the chip lands where it actually scores most, NOT just F1 -
        # the weighted base objective still drives squad shape. Per candidate week: z <= raw_value and
        # z <= M_f*chip[f] (binary), z maximised => z = raw value on the one chosen week, 0 elsewhere;
        # Sum(chip) <= 1 picks a single week. M_f is TIGHT (the most any captain/bench-of-4 can score
        # that fixture) - a loose M weakens the LP relaxation and blows up branch-and-bound.
        # A Wildcard/Free Hit occupies F1, and FPL forbids two chips in one gameweek, so when
        # wildcard_f1 is set the Bench Boost / Triple Captain timing is planned over F2..FN only
        # (never F1, the chip week). Without it, planning spans the whole window.
        chip_fixtures = fixtures[1:] if (wildcard_f1 and len(fixtures) > 1) else fixtures
        tc_vars = {f: pulp.LpVariable(f"tc_{f}_{solution_num}", cat='Binary') for f in chip_fixtures} \
            if plan_triple_captain else {}
        bb_vars = {f: pulp.LpVariable(f"bb_{f}_{solution_num}", cat='Binary') for f in chip_fixtures} \
            if plan_bench_boost else {}
        chip_terms = []
        if plan_triple_captain:
            for fixture in chip_fixtures:
                col = df[f'{fixture} XP'].fillna(0.0)
                M = float(col.max())                                    # tightest bound: the top scorer
                raw_cap = pulp.lpSum(col[i] * captain_vars[fixture][i] for i in df.index)
                z = pulp.LpVariable(f"ztc_{fixture}_{solution_num}", lowBound=0, upBound=M)
                prob += z <= raw_cap
                prob += z <= M * tc_vars[fixture]
                chip_terms.append(z)
            prob += pulp.lpSum(tc_vars.values()) <= 1
        if plan_bench_boost:
            for fixture in chip_fixtures:
                col = df[f'{fixture} XP'].fillna(0.0)
                M = float(col.nlargest(4).sum())                        # tightest bound: the top 4
                raw_bench = pulp.lpSum(col[i] * bench_vars[fixture][i] for i in df.index)
                z = pulp.LpVariable(f"zbb_{fixture}_{solution_num}", lowBound=0, upBound=M)
                prob += z <= raw_bench
                prob += z <= M * bb_vars[fixture]
                chip_terms.append(z)
            prob += pulp.lpSum(bb_vars.values()) <= 1
        if plan_triple_captain and plan_bench_boost:
            for fixture in chip_fixtures:
                prob += tc_vars[fixture] + bb_vars[fixture] <= 1        # one chip per gameweek
        if chip_terms:
            xp_expr = xp_expr + pulp.lpSum(chip_terms)

        # Value preference: charge value_weight weighted-XP per £1.0m of squad cost, so the optimiser
        # keeps money in the bank unless XP pays for the spend. A transfer to a player £0.1m cheaper is
        # then taken even at up to value_weight*0.1 lower weighted XP (value_weight=1.0 -> 0.5 XP for a
        # £0.5m saving, per Tyrone's spec). value_weight=0.0 -> pure XP, unchanged. Folded into xp_expr
        # so the tie-break ceiling/tolerance track the SAME objective; reported points are recomputed
        # from the chosen squad below, so this only steers selection, it does not distort displayed XP.
        if value_weight:
            squad_cost = pulp.lpSum(df.loc[i, 'Cost'] * squad_vars[i] for i in df.index)
            xp_expr = xp_expr - value_weight * squad_cost
        prob += xp_expr

        # Constraint 1: Exactly 15 players in squad
        prob += pulp.lpSum([squad_vars[i] for i in df.index]) == 15

        # Constraint 2: Squad position requirements
        squad_position_requirements = {'GK': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}
        for position, required_count in squad_position_requirements.items():
            position_players = df[df['Position'] == position].index
            prob += pulp.lpSum([squad_vars[i] for i in position_players]) == required_count

        # Constraint 3: Maximum 3 players per team. Generic 0-XP fillers carry no committed
        # team (you would pick a real filler from whichever team has room), so exempt them.
        unique_teams = [t for t in df['Team'].unique() if t != GENERIC_TEAM]
        for team in unique_teams:
            team_players = df[df['Team'] == team].index
            prob += pulp.lpSum([squad_vars[i] for i in team_players]) <= 3

        # NEW Constraint: Maximum defensive players (GK + DEF) per team
        for team in unique_teams:
            defensive_players = df[(df['Team'] == team) & (df['Position'].isin(['GK', 'DEF']))].index
            prob += pulp.lpSum([squad_vars[i] for i in defensive_players]) <= max_defensive_players_per_team

        # Constraint 4: Transfer logic
        # Current players: either stay (squad_vars[i] = 1, transfer_out_vars[i] = 0)
        # or leave (squad_vars[i] = 0, transfer_out_vars[i] = 1)
        for i in current_team_indices:
            prob += squad_vars[i] + transfer_out_vars[i] == 1

        # New players: either not selected (squad_vars[i] = 0, transfer_in_vars[i] = 0)
        # or transferred in (squad_vars[i] = 1, transfer_in_vars[i] = 1)
        for i in df.index:
            if i not in current_team_indices:
                prob += squad_vars[i] == transfer_in_vars.get(i, 0)

        # Constraint 5: force-EXCLUDE — these players must NOT be in the final squad. squad_vars=0
        # sells them if currently owned (via the stay/leave constraint above) or just bars the buy if
        # not owned — more general than the old force_transfer_out, which only handled owned players.
        for forced_idx in forced_out_indices:
            prob += squad_vars[forced_idx] == 0

        # Constraint 5b: force-INCLUDE — these players must BE in the final squad (an owned player
        # protected from sale, or a pickup to test). The transfer-logic constraints above set their
        # transfer_in var automatically when they are not already owned.
        for forced_idx in forced_in_indices:
            prob += squad_vars[forced_idx] == 1

        # Constraint 6: Maximum transfers
        total_transfers = []
        total_transfers.extend([transfer_out_vars[i] for i in current_team_indices])
        total_transfers.extend([transfer_in_vars[i] for i in transfer_in_vars])

        prob += pulp.lpSum(total_transfers) <= max_transfers * 2  # Each transfer involves out + in

        # Constraint 7: Equal transfers in and out
        transfers_out = pulp.lpSum([transfer_out_vars[i] for i in current_team_indices])
        transfers_in = pulp.lpSum([transfer_in_vars[i] for i in transfer_in_vars])
        prob += transfers_out == transfers_in

        # Constraint 8: Budget constraint
        cost_terms = []

        # Add costs of players staying in team
        for i in current_team_indices:
            cost_terms.append(df.loc[i, 'Cost'] * (1 - transfer_out_vars[i]))

        # Add costs of new players transferred in
        for i in transfer_in_vars:
            cost_terms.append(df.loc[i, 'Cost'] * transfer_in_vars[i])

        prob += pulp.lpSum(cost_terms) <= total_budget

        # Constraint 9: Starting XI constraints for each fixture
        starting_position_requirements = {'GK': 1, 'DEF': 3, 'MID': 2, 'FWD': 1}  # Minimum requirements

        for fixture in fixtures:
            # Exactly 11 starters per fixture
            prob += pulp.lpSum([starting_vars[fixture][i] for i in df.index]) == 11

            # Position requirements for starting XI (minimum)
            for position, min_count in starting_position_requirements.items():
                position_players = df[df['Position'] == position].index
                prob += pulp.lpSum([starting_vars[fixture][i] for i in position_players]) >= min_count

            # Maximum position constraints for starting XI
            max_gk = 1
            max_def = 5
            max_mid = 5
            max_fwd = 3

            gk_players = df[df['Position'] == 'GK'].index
            def_players = df[df['Position'] == 'DEF'].index
            mid_players = df[df['Position'] == 'MID'].index
            fwd_players = df[df['Position'] == 'FWD'].index

            prob += pulp.lpSum([starting_vars[fixture][i] for i in gk_players]) <= max_gk
            prob += pulp.lpSum([starting_vars[fixture][i] for i in def_players]) <= max_def
            prob += pulp.lpSum([starting_vars[fixture][i] for i in mid_players]) <= max_mid
            prob += pulp.lpSum([starting_vars[fixture][i] for i in fwd_players]) <= max_fwd

        # Constraint 10: Captain constraints for each fixture
        for fixture in fixtures:
            # Exactly 1 captain per fixture
            prob += pulp.lpSum([captain_vars[fixture][i] for i in df.index]) == 1

            # Captain must be a starter
            for i in df.index:
                prob += captain_vars[fixture][i] <= starting_vars[fixture][i]

        # Constraint 11 (bench) is implied: bench_vars = squad - starting (see 4. above).

        # Constraint 12: Starting players must be in squad
        for fixture in fixtures:
            for i in df.index:
                prob += starting_vars[fixture][i] <= squad_vars[i]

        # NEW: Constraint 13: Exclude previously found transfer combinations
        for prev_combination in excluded_transfer_combinations:
            out_indices = prev_combination['out']
            in_indices = prev_combination['in']

            # A 0-transfer solution has no combination to ban - force at least one
            # transfer instead, so later solutions surface the next-best alternatives
            if not out_indices and not in_indices:
                prob += pulp.lpSum([transfer_out_vars[i] for i in current_team_indices]) >= 1
                continue

            # This combination cannot be used again
            # Sum of all matching transfer_out and transfer_in must be < total transfers
            matching_transfers = []
            for idx in out_indices:
                if idx in transfer_out_vars:
                    matching_transfers.append(transfer_out_vars[idx])
            for idx in in_indices:
                if idx in transfer_in_vars:
                    matching_transfers.append(transfer_in_vars[idx])

            # If all these transfers match, sum would equal len(matching_transfers)
            # We prevent this by requiring sum < len(matching_transfers)
            if matching_transfers:
                prob += pulp.lpSum(matching_transfers) <= len(matching_transfers) - 1

        # Minimum-gain gate: only ALLOW transfers that clear the improvement thresholds, else the
        # optimiser HOLDS (0 transfers). `made`=1 iff any transfer is made; when made, the F1 XI gain,
        # the F2..F_last ("remaining"/tail) XI gain, and the total (weighted, incl bench) gain over the
        # CURRENT squad must each clear their threshold (a big-M relaxes them when made=0). All three 0
        # (default) => nothing added, behaviour unchanged. min_f1_gain = RAW F1 XI+captain; min_remaining
        # _gain = WEIGHTED F2..F_last XI+captain (the tail - catches rent-shaped moves); min_total_gain =
        # WEIGHTED total incl bench (= the objective). Metrics match the displayed improvement lines.
        gate_active = False
        if min_f1_gain > 0 or min_total_gain > 0 or min_remaining_gain > 0:
            if gate_base is not None:
                gate_active = True
                base_total, base_start_all, _, base_f1 = gate_base   # wtd+bench, wtd XI+cap, f1+bench, f1 XI+cap
                made = pulp.LpVariable(f"gate_made_{solution_num}", cat='Binary')
                n_in = pulp.lpSum(transfer_in_vars[i] for i in transfer_in_vars)
                prob += n_in >= made                     # made=1 => at least one transfer
                prob += n_in <= max_transfers * made      # made=0 => zero transfers (hold)
                bigM = 1e4
                if min_total_gain > 0:
                    prob += gate_xp_expr - base_total >= min_total_gain - bigM * (1 - made)
                if min_f1_gain > 0:
                    f1 = fixtures[0]
                    f1_expr = pulp.lpSum(df.loc[i, f'{f1} XP'] * (starting_vars[f1][i] + captain_vars[f1][i])
                                         for i in df.index) + cover_exprs.get(f1, 0)
                    prob += f1_expr - base_f1 >= min_f1_gain - bigM * (1 - made)
                if min_remaining_gain > 0 and len(fixtures) > 1:
                    # F2..F_last only: weighted starting-XI + captain gain (the "tail"). Baseline tail =
                    # weighted-all XI+cap minus the weight[0]-scaled F1 XI+cap.
                    base_remaining = base_start_all - weights[0] * base_f1
                    remaining_expr = pulp.lpSum(
                        weights[k] * df.loc[i, f'{fixtures[k]} XP']
                        * (starting_vars[fixtures[k]][i] + captain_vars[fixtures[k]][i])
                        for k in range(1, len(fixtures)) for i in df.index) + pulp.lpSum(
                        weights[k] * cover_exprs[fixtures[k]]
                        for k in range(1, len(fixtures)) if fixtures[k] in cover_exprs)
                    prob += remaining_expr - base_remaining >= min_remaining_gain - bigM * (1 - made)
            else:
                print("  WARNING: min-gain gate skipped (baseline optimiser unavailable)")

        # Chip planning adds big-M integer structure that can make CBC run long or exhaust memory on
        # this large model, so bound it: a time limit + small optimality gap returns the incumbent
        # instead of crashing. Off-chips runs keep the exact solver as before (no behaviour change).
        _solver = (pulp.PULP_CBC_CMD(msg=0, timeLimit=900, gapRel=0.002)
                   if (plan_bench_boost or plan_triple_captain) else pulp.PULP_CBC_CMD(msg=0))

        # Two-stage tie-break (optional): find the XP ceiling once, then among squads within
        # xp_tolerance of it, maximise ownership (differential = favour low-owned, template =
        # high-owned). This shapes the SQUAD / transfers only — the XI you field is ALWAYS set
        # afterwards by pure XP (pure_xp_lineup), never by ownership.
        if tie_breaker == 'ownership':
            if max_xp is None:
                prob.solve(_solver)                           # stage 1: the pure-XP ceiling
                if prob.status == pulp.LpStatusOptimal:
                    max_xp = pulp.value(xp_expr)
            if max_xp is not None:
                sign = -1.0 if tie_break_mode == 'differential' else 1.0
                # Over the SQUAD, not the solver's F1 lineup (2026-12-16): counting only F1 starters let
                # differential mode spend the tolerance benching a popular player in its own lineup -
                # which the real XI (picked on pure XP) then undid - instead of not buying him.
                secondary = pulp.lpSum(sign * float(df.loc[i, '_ownership']) * squad_vars[i]
                                       for i in df.index)
                # Keep what you already own when it doesn't cost XP. This settles the fungible
                # slots the ownership tilt can't see — above all the BENCH KEEPER: a benched GK is
                # worth ~nothing, so without this the optimiser freely swaps your owned Palmer for
                # another equivalent keeper. Ranked below ownership (0.01 vs ~1/point), above XP.
                keep_owned = pulp.lpSum(squad_vars[i] for i in current_team_indices)
                prob += xp_expr >= max_xp - xp_tolerance      # stay within tolerance of optimal
                prob += secondary + 0.01 * keep_owned + 1e-4 * xp_expr   # tilt > keep-owned > XP

        # Solve the problem
        prob.solve(_solver)

        # Check solution status
        status = pulp.LpStatus[prob.status]
        if prob.status != pulp.LpStatusOptimal and status == 'Infeasible' and solution_num > 0 \
                and (gate_active or max_xp is not None):
            # EXPECTED end of the list, not an error: every later solution must differ from the ones
            # above (a HOLD forces >= 1 transfer), and nothing left clears the gate / tie-break band.
            if gate_active:
                parts = []
                if min_f1_gain > 0:
                    parts.append(f"next-GW XI +{min_f1_gain:.2f}")
                if min_total_gain > 0:
                    parts.append(f"weighted total +{min_total_gain:.2f}")
                if min_remaining_gain > 0 and len(fixtures) > 1:
                    parts.append(f"weighted F2-F{len(fixtures)} XI +{min_remaining_gain:.2f}")
                kind = "single transfer" if max_transfers == 1 else f"move of 1-{max_transfers} transfers"
                only_hold = all(not c['out'] and not c['in'] for c in excluded_transfer_combinations)
                if only_hold:
                    print(f"No {kind} clears the min-gain gate ({', '.join(parts)}) - HOLD is the only option.")
                else:
                    print(f"No other {kind} clears the min-gain gate ({', '.join(parts)}) - "
                          f"{solution_num} option(s) above.")
            if max_xp is not None:
                print(f"No other squad within {xp_tolerance:.2f} XP of the best (ownership tie-break tolerance) - "
                      f"{solution_num} option(s) above.")
            break
        print(f"Solution #{solution_num + 1} Status: {status}")

        if prob.status != pulp.LpStatusOptimal:
            print(f"No more optimal solutions found after {solution_num} solution(s)")
            break

        # Extract results
        final_squad_indices = []
        for i in df.index:
            if (squad_vars[i].varValue or 0) > 0.5:
                final_squad_indices.append(i)

        transfers_out = []
        for i in current_team_indices:
            if (transfer_out_vars[i].varValue or 0) > 0.5:
                transfers_out.append(i)

        transfers_in = []
        for i in transfer_in_vars:
            if (transfer_in_vars[i].varValue or 0) > 0.5:
                transfers_in.append(i)

        # Add this combination to excluded list
        excluded_transfer_combinations.append({
            'out': transfers_out.copy(),
            'in': transfers_in.copy()
        })

        # Extract starting XI and captains for each fixture
        starting_lineups = {}
        captains = {}
        bench_players = {}

        # The LP's starting_vars can be tilted by the ownership tie-break; that tilt is
        # allowed to shape the SQUAD (transfers) exactly as before. But once the 15 is fixed,
        # ALWAYS set the XI / bench order / captain by pure expected points, so who you field
        # is never affected by ownership. (Tyrone, 2026-08-21.)
        vice_captains, cover_points = {}, {}
        for fixture in fixtures:
            xi, bench, _ = pure_xp_lineup(final_squad_indices, df, f'{fixture} XP')
            cap, vice, cover_pts = captain_and_vice(xi, df, fixture, cover=vice_captain_cover)
            starting_lineups[fixture] = xi
            bench_players[fixture] = bench
            captains[fixture] = cap
            vice_captains[fixture] = vice
            cover_points[fixture] = cover_pts
        # SCORING uses the same basis as the baseline/gate: XI picked on the adjusted 'F1 XP'. Only differs
        # from the fielded lineup above when fixture risk is active (F1 XP Raw present).
        s_xi, s_bench, s_cap, s_cover = dict(starting_lineups), dict(bench_players), dict(captains), dict(cover_points)
        if "F1 XP Raw" in df.columns and fixtures and fixtures[0] == "F1":
            xi, bench, _ = pure_xp_lineup(final_squad_indices, df, 'F1 XP', raw_pick=False)
            cap, _, cover_pts = captain_and_vice(xi, df, 'F1', cover=vice_captain_cover, col='F1 XP')
            s_xi['F1'], s_bench['F1'], s_cap['F1'], s_cover['F1'] = xi, bench, cap, cover_pts

        # Chip plan (reported on the ACTUAL fielded lineup, RAW per-fixture XP): the fixture where a
        # Triple Captain / Bench Boost would score most across the horizon.
        triple_captain_plan = bench_boost_plan = None
        # A Wildcard/Free Hit occupies F1, so BB/TC can't be played there — exclude F1 from the
        # reported plan too (mirrors the LP's chip_fixtures), else the argmax can still pick F1.
        chip_cand = fixtures[1:] if (wildcard_f1 and len(fixtures) > 1) else fixtures
        if plan_triple_captain:
            tc_by_fix = {f: float(df.loc[captains[f], f'{f} XP']) for f in chip_cand}
            bf = max(tc_by_fix, key=tc_by_fix.get)
            triple_captain_plan = {'fixture': bf, 'player': df.loc[captains[bf], 'Player Name'],
                                   'value': round(tc_by_fix[bf], 2)}
        if plan_bench_boost:
            bb_by_fix = {f: float(sum(df.loc[i, f'{f} XP'] for i in bench_players[f])) for f in chip_cand}
            bf = max(bb_by_fix, key=bb_by_fix.get)
            bench_boost_plan = {'fixture': bf, 'value': round(bb_by_fix[bf], 2)}

        final_squad = df.loc[final_squad_indices].copy()
        transfers_out_players = df.loc[transfers_out].copy() if transfers_out else pd.DataFrame()
        transfers_in_players = df.loc[transfers_in].copy() if transfers_in else pd.DataFrame()

        final_cost = final_squad['Cost'].sum()
        budget_used = final_cost
        budget_remaining = total_budget - budget_used

        # Calculate points for different objective components
        total_starting_points = 0
        total_captain_points = 0
        total_bench_points = 0

        for i, fixture in enumerate(fixtures):
            fixture_col = f'{fixture} XP'
            weight = weights[i]

            # Starting points
            for player_idx in s_xi[fixture]:
                total_starting_points += df.loc[player_idx, fixture_col] * weight

            # Captain bonus points (+ the vice's share when the captain might not play)
            if fixture in s_cap:
                captain_idx = s_cap[fixture]
                total_captain_points += (df.loc[captain_idx, fixture_col] + s_cover[fixture]) * weight

            # Bench points - outfielders by sub order, GK separately
            total_bench_points += weight * bench_points_for_fixture(
                df, s_bench[fixture], fixture_col, bench_slot_weights[i], gk_bench_weights[i])

        final_points = total_starting_points + total_captain_points + total_bench_points

        # Calculate starting XI points without bench
        starting_xi_points = total_starting_points + total_captain_points

        # Calculate F1 (next gameweek) points from optimizer's solution
        f1_fixture = fixtures[0]
        f1_starting_points = 0
        f1_captain_points = 0
        f1_bench_points = 0

        for player_idx in s_xi[f1_fixture]:
            f1_starting_points += df.loc[player_idx, 'F1 XP']

        if f1_fixture in s_cap:
            captain_idx = s_cap[f1_fixture]
            f1_captain_points += df.loc[captain_idx, 'F1 XP'] + s_cover[f1_fixture]

        f1_bench_points = bench_points_for_fixture(
            df, s_bench[f1_fixture], 'F1 XP', bench_slot_weights[0], gk_bench_weights[0])

        f1_starting_xi_points = f1_starting_points + f1_captain_points
        f1_total_points = f1_starting_xi_points + f1_bench_points

        num_transfers = len(transfers_out)
        current_total_with_bench_weight, current_starting_weighted, current_f1_squad_total, current_f1_starting_xi = \
            baseline_result

        # Calculate improvements
        points_improvement = final_points - current_total_with_bench_weight
        starting_xi_improvement = starting_xi_points - current_starting_weighted

        f1_squad_improvement = f1_total_points - current_f1_squad_total
        f1_starting_improvement = f1_starting_xi_points - current_f1_starting_xi

        # Fix: For 0 transfers, improvements should be 0
        if num_transfers == 0:
            points_improvement = 0.0
            starting_xi_improvement = 0.0
            f1_squad_improvement = 0.0
            f1_starting_improvement = 0.0

        # Store F1 breakdown for display
        f1_breakdown = {
            'current_f1_starting_xi': current_f1_starting_xi,
            'f1_starting_xi_points': f1_starting_xi_points,
        }

        solution_result = {
            'solution_number': solution_num + 1,
            'final_squad': final_squad,
            'transfers_out': transfers_out_players,
            'transfers_in': transfers_in_players,
            'starting_lineups': starting_lineups,
            'captains': captains,
            'vice_captains': vice_captains,
            'cover_points': cover_points,
            'bench_players': bench_players,
            'final_cost': final_cost,
            'total_budget': total_budget,
            'budget_remaining': budget_remaining,
            'final_points': final_points,
            'starting_xi_points': starting_xi_points,
            'total_starting_points': total_starting_points,
            'total_captain_points': total_captain_points,
            'total_bench_points': total_bench_points,
            'current_points': current_total_with_bench_weight,
            'current_starting_weighted': current_starting_weighted,
            'current_total_with_bench_weight': current_total_with_bench_weight,
            'points_improvement': points_improvement,
            'starting_xi_improvement': starting_xi_improvement,
            'f1_total_points': f1_total_points,
            'f1_starting_xi_points': f1_starting_xi_points,
            'current_f1_squad_total': current_f1_squad_total,
            'current_f1_starting_xi': current_f1_starting_xi,
            'f1_squad_improvement': f1_squad_improvement,
            'f1_starting_improvement': f1_starting_improvement,
            'f1_breakdown': f1_breakdown,
            'num_transfers': num_transfers,
            'max_transfers': max_transfers,
            'weights': weights,
            'additional_budget': additional_budget,
            'fixtures': fixtures,
            'bench_slot_weights': bench_slot_weights,
            'gk_bench_weights': gk_bench_weights,
            'force_exclude_players': force_exclude_players,
            'force_include_players': force_include_players,
            'forced_out_indices': forced_out_indices,
            'max_defensive_players_per_team': max_defensive_players_per_team,
            'triple_captain_plan': triple_captain_plan,
            'bench_boost_plan': bench_boost_plan,
            'baseline_result': baseline_result,
        }

        all_solutions.append(solution_result)

    # Return the finalised pool alongside the solutions: departed players dropped, fungible
    # fillers collapsed/renamed, index reset. Every display keyed by solution indices MUST use
    # THIS df, or names/indices will not line up (role table blanks out, horizon XI collapses).
    return all_solutions, df


def display_f1_starting_xi_comparison(solution, df, current_team_indices, transfers_out):
    print(f"\n  Detailed F1 Starting XI Comparison for Option {solution['solution_number']}:")
    print("  " + "-" * 76)

    # Get current team staying players
    current_staying_indices = [idx for idx in current_team_indices if idx not in transfers_out]

    # Sort by F1 XP to find current starting XI
    current_f1_values = []
    for idx in current_staying_indices:
        current_f1_values.append({
            'idx': idx,
            'name': df.loc[idx, 'Player Name'],
            'team': df.loc[idx, 'Team'],
            'f1_xp': df.loc[idx, 'F1 XP'],
            'position': df.loc[idx, 'Position']
        })

    current_f1_values.sort(key=lambda x: x['f1_xp'], reverse=True)

    print(f"\n  CURRENT Starting XI (top 11 by F1 XP from remaining {len(current_staying_indices)} players):")
    current_xi_total = 0
    for i, player in enumerate(current_f1_values[:11], 1):
        print(f"    {i:2d}. {player['name']:<25} {player['team']:<12} {player['f1_xp']:>5.2f} pts")
        current_xi_total += player['f1_xp']
    print(f"    {'TOTAL:':<28} {'':<12} {current_xi_total:>5.2f} pts")

    # Show new starting XI
    f1_fixture = solution['fixtures'][0]
    starting_lineup_indices = solution['starting_lineups'][f1_fixture]
    captain_idx = solution['captains'].get(f1_fixture)

    print(f"\n  NEW Starting XI (optimised):")
    new_xi_total = 0
    new_xi_players = []
    for idx in starting_lineup_indices:
        is_captain = (idx == captain_idx)
        captain_bonus = df.loc[idx, 'F1 XP'] if is_captain else 0
        new_xi_players.append({
            'name': df.loc[idx, 'Player Name'],
            'team': df.loc[idx, 'Team'],
            'f1_xp': df.loc[idx, 'F1 XP'],
            'is_captain': is_captain,
            'is_new': idx in solution['transfers_in'].index.tolist() if len(solution['transfers_in']) > 0 else False
        })
        new_xi_total += df.loc[idx, 'F1 XP']
        if is_captain:
            new_xi_total += captain_bonus

    new_xi_players.sort(key=lambda x: x['f1_xp'], reverse=True)

    for i, player in enumerate(new_xi_players, 1):
        captain_mark = " (C)" if player['is_captain'] else ""
        new_mark = " *NEW*" if player['is_new'] else ""
        print(
            f"    {i:2d}. {player['name']:<25} {player['team']:<12} {player['f1_xp']:>5.2f} pts{captain_mark}{new_mark}")
    print(f"    {'TOTAL:':<28} {'':<12} {new_xi_total:>5.2f} pts")

    print(f"\n  Improvement: +{new_xi_total - current_xi_total:.2f} pts")
    print("  " + "-" * 76)


def load_league_ownership(league_id, my_entry=None):
    """Mini-league ownership % per player (canonical names): the share of the league's managers whose
    latest cached squad holds him. Reads tools/league_differentials.py's cache only (no API calls) -
    run `tools/league_differentials.py --league ID` first to fill/refresh it. Your own entry is
    excluded. Returns ({name: pct}, description) or ({}, None) when the cache is missing."""
    import glob
    import json
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs", "league_cache")
    try:
        ent = json.load(open(os.path.join(cache, f"entries_{league_id}.json"), encoding="utf-8"))
        files = sorted(glob.glob(os.path.join(cache, "squads_gw*.json")),
                       key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit())))
        if not files:
            raise FileNotFoundError("no squads_gw*.json")
    except (OSError, ValueError) as exc:
        print(f"  (league {league_id} ownership unavailable: {exc}; run "
              f"tools/league_differentials.py --league {league_id} first) - using global ownership")
        return {}, None
    if my_entry is None:
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
            from league_differentials import DEFAULT_ENTRY as my_entry
        except Exception:
            my_entry = None
    ids = [str(e[0]) for e in ent.get("entries", []) if str(e[0]) != str(my_entry)]
    held, gw_file = [], None
    for f in reversed(files):              # newest gameweek that holds at least half this league's squads
        sq = json.load(open(f, encoding="utf-8"))
        got = [sq[i] for i in ids if i in sq]
        if ids and len(got) >= len(ids) / 2:
            held, gw_file = got, f
            break
    if not held:
        print(f"  (league {league_id}: no cached gameweek holds its squads; run "
              f"tools/league_differentials.py --league {league_id}) - using global ownership")
        return {}, None
    count = {}
    for sq in held:
        for pid in sq:
            count[pid] = count.get(pid, 0) + 1
    try:
        from fpl_pipeline import config
        roster = pd.read_csv(os.path.join(config.OUTPUTS_DIR, "fpl_players.csv"), usecols=["player_id", "name"])
        name_of = dict(zip(roster["player_id"], roster["name"]))
    except Exception as exc:
        print(f"  (league ownership: roster unavailable: {exc}) - using global ownership")
        return {}, None
    own = {name_of[pid]: 100.0 * c / len(held) for pid, c in count.items() if pid in name_of}
    gw = "".join(ch for ch in os.path.basename(gw_file) if ch.isdigit())
    return own, f"'{ent.get('name', league_id)}' ownership ({len(held)} managers, GW{gw} squads)"


def load_ownership():
    """Global FPL ownership % per player, keyed by our canonical names.

    Not in the master (it is not a projection input), so it is read straight from the FPL
    snapshot. Best-effort: an empty mapping just leaves the column blank rather than
    breaking a transfer run.
    """
    try:
        from fpl_pipeline import config, names
        path = os.path.join(config.FPL_DATA_DIR, "playerstats.csv")
        keep = {"id", "gw", "first_name", "second_name", "selected_by_percent"}
        d = pd.read_csv(path, usecols=lambda c: c in keep)
        if "gw" in d.columns:
            d = d.sort_values("gw").drop_duplicates(subset="id", keep="last")
        full = names.apply_player_names(d["first_name"] + " " + d["second_name"])
        return dict(zip(full, d["selected_by_percent"]))
    except Exception as exc:
        print(f"  (ownership unavailable: {exc})")
        return {}


def display_role_frequency(solution, df, fixtures):
    """For ONE solution: across the fixture horizon, how many gameweeks each player
    spends starting / 1st sub / 2nd sub / 3rd sub (backup GK shown separately).

    Bench sub order follows the optimiser's own convention in bench_points_for_fixture:
    among benched outfielders, the highest projected XP for that fixture is the 1st sub
    (most likely to actually earn points via an auto-substitution), and so on. So a player
    who is "1st sub" in 5 of 8 gameweeks is the squad's most valuable non-guaranteed body.
    """
    n = len(fixtures)
    roles = {}   # name -> [starts, sub1, sub2, sub3, gk_bench]
    meta = {}
    for _, p in solution['final_squad'].iterrows():
        roles[p['Player Name']] = [0, 0, 0, 0, 0]
        meta[p['Player Name']] = (p['Position'], p['Team'], p['Cost'])
    idx_name = dict(zip(df.index, df['Player Name']))

    for fx in fixtures:
        starters = set(solution['starting_lineups'].get(fx, []))
        bench = solution['bench_players'].get(fx, [])
        for i in starters:
            nm = idx_name.get(i)
            if nm in roles:
                roles[nm][0] += 1
        gk_bench = [i for i in bench if df.loc[i, 'Position'] == 'GK']
        out_bench = sorted((i for i in bench if df.loc[i, 'Position'] != 'GK'),
                           key=lambda i: df.loc[i, f'{fx} XP'], reverse=True)
        for slot, i in enumerate(out_bench[:3]):
            nm = idx_name.get(i)
            if nm in roles:
                roles[nm][slot + 1] += 1
        for i in gk_bench:
            nm = idx_name.get(i)
            if nm in roles:
                roles[nm][4] += 1

    print(f"\n  ROLE ACROSS {n} FIXTURES (of {n} gameweeks, how many as each role)")
    print(f"  {'Player':<26}{'Pos':<5}{'Team':<12}{'Start':>6}{'Sub1':>6}{'Sub2':>6}"
          f"{'Sub3':>6}{'GKbn':>6}")
    order = {'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}
    for nm in sorted(roles, key=lambda k: (order.get(meta[k][0], 9), -roles[k][0])):
        pos, team, cost = meta[nm]
        st, s1, s2, s3, gb = roles[nm]
        cells = "".join(f"{v:>6}" if v else f"{'-':>6}" for v in (st, s1, s2, s3, gb))
        print(f"  {nm:<26}{pos:<5}{team:<12}{cells}")


def display_squad_frequency(all_solutions, fixtures, weights, current_team_names=None):
    """Every player appearing in ANY near-optimal squad, by position, with how often.

    The transfer-frequency view answers "what should I change?"; this answers "who is in
    the squad regardless?". A player in 20/20 solutions is one the optimiser will not give
    up whatever else it does — worth more confidence than a 3/20 player who only appears
    when some other pick goes a particular way.
    """
    n = len(all_solutions)
    if n < 2:
        return

    seen, owned = {}, set(current_team_names or [])
    xp_fixtures = list(fixtures)              # per-gameweek XP columns, the run's whole horizon
    for solution in all_solutions:
        for _, p in solution['final_squad'].iterrows():
            name = p['Player Name']
            if name not in seen:
                seen[name] = {'count': 0, 'team': p['Team'], 'cost': p['Cost'],
                              'position': p['Position'], 'f1_xp': p['F1 XP'],
                              'fix_xp': [p[f'{f} XP'] for f in xp_fixtures],
                              'weighted_xp': sum(p[f'{f} XP'] * w for f, w in zip(fixtures, weights))}
            seen[name]['count'] += 1

    ownership = load_ownership()

    width = 92 + 6 * len(xp_fixtures)
    print("\n" + "=" * width)
    print(f"SQUAD SELECTION FREQUENCY — across {n} near-optimal solutions")
    print("=" * width)
    print(f"{'Player':<28} {'Team':<12} {'Cost':<7} " + "".join(f"{f:>6}" for f in xp_fixtures)
          + f"  {'Wtd XP':<9} {'Picked':<10} {'%':<6} {'Mine':<6} {'FPL own%':<9}")

    for position in ('GK', 'DEF', 'MID', 'FWD'):
        rows = sorted(((k, v) for k, v in seen.items() if v['position'] == position),
                      key=lambda kv: (-kv[1]['count'], -kv[1]['weighted_xp']))
        if not rows:
            continue
        print(f"\n{position} ({len(rows)} distinct players across the pool)")
        print("-" * width)
        for name, d in rows:
            picked = f"{d['count']}/{n}"
            pct = d['count'] / n * 100
            own = ownership.get(name)
            own_str = f"{own:.1f}%" if own is not None else "?"
            print(f"{name:<28} {d['team']:<12} £{d['cost']:<6.1f} "
                  + "".join(f"{x:>6.2f}" for x in d['fix_xp'])
                  + f"  {d['weighted_xp']:<9.2f} {picked:<10} "
                  f"{pct:<5.0f}% {'yes' if name in owned else '':<6} {own_str:<9}")

    locks = sorted(k for k, v in seen.items() if v['count'] == n)
    marginal = sorted((k for k, v in seen.items() if v['count'] <= max(1, n // 5)),
                      key=lambda k: seen[k]['position'])
    print("\n" + "-" * 110)
    print(f"In EVERY solution ({len(locks)}): {', '.join(locks) if locks else 'none'}")
    if marginal:
        print(f"Marginal, in <=20% ({len(marginal)}): {', '.join(marginal)}")


def analyse_transfer_frequency(all_solutions, fixtures, weights):
    transfers_in_count = {}
    transfers_out_count = {}

    for solution in all_solutions:
        # Count transfers out
        for _, player in solution['transfers_out'].iterrows():
            player_name = player['Player Name']
            if player_name not in transfers_out_count:
                # Calculate weighted expected points
                weighted_xp = 0
                for i, fixture in enumerate(fixtures):
                    weighted_xp += player[f'{fixture} XP'] * weights[i]

                transfers_out_count[player_name] = {
                    'count': 0,
                    'team': player['Team'],
                    'cost': player['Cost'],
                    'position': player['Position'],
                    'f1_xp': player['F1 XP'],
                    'weighted_xp': weighted_xp
                }
            transfers_out_count[player_name]['count'] += 1

        # Count transfers in
        for _, player in solution['transfers_in'].iterrows():
            player_name = player['Player Name']
            if player_name not in transfers_in_count:
                # Calculate weighted expected points
                weighted_xp = 0
                for i, fixture in enumerate(fixtures):
                    weighted_xp += player[f'{fixture} XP'] * weights[i]

                transfers_in_count[player_name] = {
                    'count': 0,
                    'team': player['Team'],
                    'cost': player['Cost'],
                    'position': player['Position'],
                    'f1_xp': player['F1 XP'],
                    'weighted_xp': weighted_xp
                }
            transfers_in_count[player_name]['count'] += 1

    # Sort by frequency
    sorted_out = sorted(transfers_out_count.items(), key=lambda x: x[1]['count'], reverse=True)
    sorted_in = sorted(transfers_in_count.items(), key=lambda x: x[1]['count'], reverse=True)

    return {
        'transfers_out': sorted_out,
        'transfers_in': sorted_in,
        'total_solutions': len(all_solutions)
    }


def display_transfer_frequency(frequency_analysis, min_frequency=2):
    total_solutions = frequency_analysis['total_solutions']

    print("\n" + "=" * 110)
    print("TRANSFER FREQUENCY ANALYSIS")
    print("=" * 110)
    print(f"Based on {total_solutions} optimised solutions\n")

    # Most commonly transferred OUT
    print("MOST COMMONLY TRANSFERRED OUT:")
    print("-" * 110)
    print(
        f"{'Player':<30} {'Team':<12} {'Pos':<5} {'Cost':<8} {'F1 XP':<8} {'Horizon XP':<10} {'Frequency':<12} {'%':<8}")
    print("-" * 110)

    has_common_out = False
    for player_name, data in frequency_analysis['transfers_out']:
        if data['count'] >= min_frequency:
            has_common_out = True
            frequency_pct = (data['count'] / total_solutions) * 100
            print(f"{player_name:<30} {data['team']:<12} {data['position']:<5} "
                  f"£{data['cost']:.1f}m{'':<3} {data['f1_xp']:.1f}{'':<6} "
                  f"{data['weighted_xp']:.1f}{'':<8} "
                  f"{data['count']}/{total_solutions}{'':<6} {frequency_pct:.0f}%")

    if not has_common_out:
        print(f"No players transferred out in {min_frequency}+ solutions")

    # Most commonly transferred IN
    print("\n\nMOST COMMONLY TRANSFERRED IN:")
    print("-" * 110)
    print(
        f"{'Player':<30} {'Team':<12} {'Pos':<5} {'Cost':<8} {'F1 XP':<8} {'Horizon XP':<10} {'Frequency':<12} {'%':<8}")
    print("-" * 110)

    has_common_in = False
    for player_name, data in frequency_analysis['transfers_in']:
        if data['count'] >= min_frequency:
            has_common_in = True
            frequency_pct = (data['count'] / total_solutions) * 100
            print(f"{player_name:<30} {data['team']:<12} {data['position']:<5} "
                  f"£{data['cost']:.1f}m{'':<3} {data['f1_xp']:.1f}{'':<6} "
                  f"{data['weighted_xp']:.1f}{'':<8} "
                  f"{data['count']}/{total_solutions}{'':<6} {frequency_pct:.0f}%")

    if not has_common_in:
        print(f"No players transferred in {min_frequency}+ solutions")

    # Key insights
    print("\n\nKEY INSIGHTS:")
    print("-" * 110)

    consensus_out = [name for name, data in frequency_analysis['transfers_out']
                     if data['count'] / total_solutions > 0.2]
    consensus_in = [name for name, data in frequency_analysis['transfers_in']
                    if data['count'] / total_solutions > 0.2]

    if consensus_out:
        print(f"Consensus transfers OUT (>20%): {', '.join(consensus_out)}")
    else:
        print("No consensus transfers out (none appear in >20% of solutions)")

    if consensus_in:
        print(f"Consensus transfers IN (>20%): {', '.join(consensus_in)}")
    else:
        print("No consensus transfers in (none appear in >20% of solutions)")


def build_hold_pseudo_solution(df, current_team_indices, fixtures, weighted_total, bank=0.0,
                               vice_captain_cover=True):
    """A solution-shaped dict for HOLDING the current squad (0 transfers).

    Picks each fixture's best legal XI (by that fixture's raw XP), captain = top starter,
    bench = the remaining four. The baseline objective is separable across fixtures, so this
    per-fixture greedy XI matches the LP baseline's lineup; `weighted_total` (from
    calculate_optimised_baseline) supplies the ranking column so it's directly comparable.
    """
    if not current_team_indices:
        return None
    pos = {i: df.loc[i, 'Position'] for i in current_team_indices}
    starting_lineups, captains, bench_players, cover_points = {}, {}, {}, {}
    for f in fixtures:
        col = f"{f} XP"
        xp = {i: float(df.loc[i, col]) for i in current_team_indices}
        gks = sorted([i for i in current_team_indices if pos[i] == 'GK'], key=lambda i: -xp[i])
        defs = sorted([i for i in current_team_indices if pos[i] == 'DEF'], key=lambda i: -xp[i])
        mids = sorted([i for i in current_team_indices if pos[i] == 'MID'], key=lambda i: -xp[i])
        fwds = sorted([i for i in current_team_indices if pos[i] == 'FWD'], key=lambda i: -xp[i])
        best_xi, best_val = None, None
        for nd in range(3, 6):
            for nm in range(2, 6):
                nf = 10 - nd - nm
                if nf < 1 or nf > 3:
                    continue
                if len(gks) < 1 or len(defs) < nd or len(mids) < nm or len(fwds) < nf:
                    continue
                xi = [gks[0]] + defs[:nd] + mids[:nm] + fwds[:nf]
                val = sum(xp[i] for i in xi)
                if best_val is None or val > best_val:
                    best_val, best_xi = val, xi
        if best_xi is None:                       # squad can't field a legal XI for this fixture
            return None
        cap, _, cover_pts = captain_and_vice(best_xi, df, f, cover=vice_captain_cover)
        bench = [i for i in current_team_indices if i not in best_xi]
        starting_lineups[f] = best_xi
        captains[f] = cap
        cover_points[f] = cover_pts
        bench_players[f] = bench
    return {
        'solution_number': 0, 'num_transfers': 0, 'budget_remaining': bank,
        'final_points': weighted_total, 'fixtures': fixtures,
        'starting_lineups': starting_lineups, 'captains': captains, 'bench_players': bench_players,
        'cover_points': cover_points,
    }


def horizon_bands(solution, df):
    """Raw (unweighted) XI and bench XP, split into near / mid / far fixture bands.

    Deliberately UNWEIGHTED, unlike the optimiser's objective: this answers "what does
    this squad actually score, and when?", so the bands are comparable across solutions
    and readable as points. The weighted figure remains 'Total Starting Points' above.

    XI includes the captain bonus and the vice-captain cover (the vice's armband share when the
    captain may not play) - both real return, and both already in the Weighted column - so the
    HOLD F1 XI equals "Current starting XI (raw pts)". Bench is the plain sum of the four subs,
    i.e. what a Bench Boost on that fixture would be worth.
    """
    fixtures = solution['fixtures']
    bands = [("F1", [fixtures[0]]),
             ("F2-F5", fixtures[1:5]),
             (f"F6-F{len(fixtures)}", fixtures[5:])]
    rows = []
    for label, block in bands:
        if not block:
            continue
        xi = bench = 0.0
        for f in block:
            col = f"{f} XP"
            xi += sum(df.loc[i, col] for i in solution['starting_lineups'][f])
            cap = solution['captains'].get(f)
            if cap is not None:
                xi += df.loc[cap, col] + solution.get('cover_points', {}).get(f, 0.0)
            bench += sum(df.loc[i, col] for i in solution['bench_players'][f])
        rows.append((label, xi, bench))
    rows.append(("TOTAL", sum(r[1] for r in rows), sum(r[2] for r in rows)))
    return rows


def display_horizon_table(all_solutions, df, hold_solution=None):
    """One row per computed solution, XI and bench XP split by fixture band.

    Covers EVERY solution in the pool, not just the few displayed in detail — the whole
    point of a compact table is that the also-rans are cheap to show, and a solution
    ranked 9th on the weighted objective may still have the shape you want (a strong
    opening gameweek, say, or a bench worth boosting).

    hold_solution (0 transfers) is always shown first when supplied, so every transfer
    option is read against the do-nothing baseline.
    """
    if not all_solutions or df is None:
        return
    labels = [lab for lab, _, _ in horizon_bands(all_solutions[0], df)]

    print("\n" + "=" * 112)
    print(f"XP BY HORIZON — all {len(all_solutions)} computed solutions, raw and unweighted")
    print("=" * 112)
    head = f"{'Opt':>4}{'Tr':>4}{'Bank':>7}"
    for lab in labels:
        head += f"{lab + ' XI':>11}{lab + ' Bn':>10}"
    print(head + f"{'Weighted':>11}")
    print("-" * 112)

    if hold_solution is not None:
        row = f"{'HOLD':>4}{0:>4}{hold_solution['budget_remaining']:>6.1f}m"
        for _, xi, bench in horizon_bands(hold_solution, df):
            row += f"{xi:>11.2f}{bench:>10.2f}"
        print(row + f"{hold_solution['final_points']:>11.2f}")

    for s in all_solutions:
        row = f"{s['solution_number']:>4}{s['num_transfers']:>4}{s['budget_remaining']:>6.1f}m"
        for _, xi, bench in horizon_bands(s, df):
            row += f"{xi:>11.2f}{bench:>10.2f}"
        # The RANKING objective is the full weighted total (starting XI + captain + bench),
        # not the starting XI alone — print that so the column is monotonic and Option 1 (the
        # objective maximum) reads highest. total_starting_points omits captain+bench, which is
        # exactly where a top solution can bank its edge (e.g. a stronger bench).
        print(row + f"{s['final_points']:>11.2f}")

    print("-" * 112)


def display_multi_solution_summary(all_solutions, show_f1_breakdown=True, show_detailed_f1=False,
                                   df=None, current_team_indices=None, gameweek=None):
    if not all_solutions:
        print("No solutions to display!")
        return

    print("\n" + "=" * 100)
    print("TRANSFER OPTIONS SUMMARY")
    print("=" * 100)

    for solution in all_solutions:
        squad_improvement_sign = "+" if solution['points_improvement'] >= 0 else ""
        starting_improvement_sign = "+" if solution['starting_xi_improvement'] >= 0 else ""
        f1_squad_sign = "+" if solution['f1_squad_improvement'] >= 0 else ""
        f1_starting_sign = "+" if solution['f1_starting_improvement'] >= 0 else ""

        print(f"\nOPTION {solution['solution_number']}:")
        print(
            f"  Starting XI over horizon (weighted): {solution['total_starting_points']:.2f}")
        print(
            f"  Squad gain over horizon, incl bench (weighted): {squad_improvement_sign}{solution['points_improvement']:.2f}")
        print(
            f"  Starting XI gain over horizon (weighted): {starting_improvement_sign}{solution['starting_xi_improvement']:.2f}")
        print(f"  Next GW squad gain (raw pts): {f1_squad_sign}{solution['f1_squad_improvement']:.2f}")
        print(f"  Next GW starting XI gain (raw pts): {f1_starting_sign}{solution['f1_starting_improvement']:.2f}")

        f1_gw = _f1_gameweek_from_fixtures()           # F1's real GW from the fixture window (not gw_teams)
        def _wk(fix):                                  # 'F2' -> 'GW4 (F2)' when F1 = GW3
            base = f1_gw
            if base is None:
                try:                                   # fall back to the gw_teams column ('GW2' etc.)
                    base = int(str(gameweek).upper().replace('GW', '').strip())
                except (TypeError, ValueError):
                    return fix                         # gameweek unknown/non-numeric -> fixture label only
            return f"GW{base + int(fix[1:]) - 1} ({fix})"
        if solution.get('triple_captain_plan'):
            tc = solution['triple_captain_plan']
            print(f"  Triple Captain: play in {_wk(tc['fixture'])} on {tc['player']} (+{tc['value']:.2f} raw pts)")
        if solution.get('bench_boost_plan'):
            bb = solution['bench_boost_plan']
            print(f"  Bench Boost: play in {_wk(bb['fixture'])} (+{bb['value']:.2f} raw bench pts)")

        # Show F1 breakdown if requested
        if show_f1_breakdown and 'f1_breakdown' in solution:
            breakdown = solution['f1_breakdown']
            print(f"\n  F1 Starting XI Breakdown:")
            print(f"    Current starting XI (raw pts): {breakdown['current_f1_starting_xi']:.2f}")
            print(f"    New starting XI (raw pts): {breakdown['f1_starting_xi_points']:.2f}")

        # Show detailed F1 comparison if requested
        if show_detailed_f1 and df is not None and current_team_indices is not None:
            transfers_out_indices = solution['transfers_out'].index.tolist() if len(
                solution['transfers_out']) > 0 else []
            display_f1_starting_xi_comparison(solution, df, current_team_indices, transfers_out_indices)


def display_transfer_recap(all_solutions, num_fixtures=8):
    """This week's transfers per option (out/in with F1-F3 + weighted total, money left, and the
    RENT / MARGINAL / F1 BENCH flags) — printed at the very bottom so the moves are the last thing read."""
    print("\n" + "=" * 100)
    print("THIS WEEK'S TRANSFERS")
    print("=" * 100)
    for solution in all_solutions:
        print(f"\nOPTION {solution['solution_number']}:")
        print(f"  Transfers: {solution['num_transfers']} | Budget Remaining: £{solution['budget_remaining']:.1f}m")
        if len(solution['transfers_out']) > 0:
            print(f"  Transfers Out:")
            for _, player in solution['transfers_out'].iterrows():
                print(
                    f"    - {player['Player Name']:<25} ({player['Team']}, £{player['Cost']:.1f}m, "
                    f"F1: {player['F1 XP']:.1f}, F2: {player['F2 XP']:.1f}, F3: {player['F3 XP']:.1f}, "
                    f"weighted total: {player['Weighted_Total_XP']:.1f})")

        if len(solution['transfers_in']) > 0:
            print(f"  Transfers In:")
            for _, player in solution['transfers_in'].iterrows():
                print(
                    f"    + {player['Player Name']:<25} ({player['Team']}, £{player['Cost']:.1f}m, "
                    f"F1: {player['F1 XP']:.1f}, F2: {player['F2 XP']:.1f}, F3: {player['F3 XP']:.1f}, "
                    f"weighted total: {player['Weighted_Total_XP']:.1f})")

        # Rental flag: does this transfer batch GAIN in F1 but LOSE over the tail (F2..)? That's the
        # rent-and-revert shape the ownership-weighted objective quietly favours (F6 badness is
        # discounted because you're assumed to transfer it away) — good NOW, a downgrade to HOLD, so
        # you'll likely want to sell back. Net incoming-minus-outgoing raw XP, per fixture.
        if len(solution['transfers_in']) > 0 and len(solution['transfers_out']) > 0:
            fcols = [c for c in (f"F{k} XP" for k in range(1, num_fixtures + 1))
                     if c in solution['transfers_in'].columns]
            if len(fcols) >= 2:
                delta = solution['transfers_in'][fcols].sum() - solution['transfers_out'][fcols].sum()
                f1_gain, tail_gain = float(delta.iloc[0]), float(delta.iloc[1:].sum())
                if f1_gain > 0 and tail_gain < 0:
                    print(f"    [RENT] +{f1_gain:.1f} pts in F1 but {tail_gain:.1f} over F2-F{len(fcols)} "
                          f"- rent-shaped: better now, worse to hold (expect to revert next week)")

        # Marginal / bank flag: max_transfers always prints SOME transfer, so make "nothing worth
        # doing" explicit. If the best transfer barely moves the XI over the horizon it's noise -
        # bank the FT (keep it + your options open). A brought-in player who doesn't even start F1
        # has no immediate impact; that's only a BANK signal if the horizon gain is also small
        # (else it's a legit buy-for-later), so those are flagged separately.
        MARGINAL_XI = 1.0                              # weighted horizon XI improvement (pts) below this = noise
        if len(solution['transfers_in']) > 0:
            try:
                xi_f1, _, _ = pure_xp_lineup(solution['final_squad'].index.tolist(),
                                             solution['final_squad'], 'F1 XP')
                benched_in = [p['Player Name'] for _, p in solution['transfers_in'].iterrows()
                              if p.name not in xi_f1]
            except Exception:
                benched_in = []
            xi_imp = solution.get('starting_xi_improvement', 0.0)
            if xi_imp < MARGINAL_XI:
                extra = f" ({', '.join(benched_in)} doesn't even start F1)" if benched_in else ""
                print(f"    [MARGINAL - consider banking] weighted horizon XI gain only +{xi_imp:.2f}{extra} "
                      f"- little point spending the free transfer this week")
            elif benched_in:
                print(f"    [F1 BENCH] {', '.join(benched_in)} start on the bench in F1 - no immediate "
                      f"impact; the value is in later fixtures / autosub / price, not this week")



def display_solution_detail(solution, excel_file, current_team_names):
    print(f"\n" + "=" * 100)
    print(f"DETAILED VIEW - OPTION {solution['solution_number']}")
    print("=" * 100)

    final_squad_sorted = solution['final_squad'].sort_values(['Position', 'Weighted_Total_XP'],
                                                             ascending=[True, False])

    # Per-fixture XP spread across the optimised horizon (RAW per-player XP - pre-captaincy,
    # pre-bench; the objective weights these into Weighted_Total_XP). F1 = next GW.
    fx = solution.get('fixtures') or []
    xp_cols = [f'{f} XP' for f in fx if f'{f} XP' in final_squad_sorted.columns]
    if xp_cols:
        print(f"\nPER-FIXTURE XP (raw, pre-captain/bench)  [{fx[0]} = next GW]:")
        print("-" * (27 + 7 * len(xp_cols)))
        print(f"  {'Player':<25}" + "".join(f"{f:>7}" for f, c in zip(fx, xp_cols)))
        for pos in ['GK', 'DEF', 'MID', 'FWD']:
            for _, player in final_squad_sorted[final_squad_sorted['Position'] == pos].iterrows():
                print(f"  {player['Player Name']:<25}"
                      + "".join(f"{player[c]:>7.2f}" for c in xp_cols))

    # Show starting XI for next fixture
    display_starting_lineup_from_solution(solution, fixture_num=1)


def display_starting_lineup_from_solution(solution, fixture_num=1):
    fixtures = solution['fixtures']
    if fixture_num > len(fixtures):
        print(f"Fixture {fixture_num} not available. Only {len(fixtures)} fixtures analyzed.")
        return

    fixture = fixtures[fixture_num - 1]
    starting_lineup = solution['starting_lineups'][fixture]
    captain_idx = solution['captains'].get(fixture)
    bench = solution['bench_players'][fixture]

    final_squad = solution['final_squad']

    starting_players = final_squad[final_squad.index.isin(starting_lineup)].copy()
    bench_players_data = final_squad[final_squad.index.isin(bench)].copy()

    starting_players['Is_Captain'] = starting_players.index == captain_idx
    # Vice-captain: best remaining starter by this fixture's XP (the armband fallback)
    non_captain = starting_players[~starting_players['Is_Captain']]
    vice_captain_idx = non_captain[lineup_col(non_captain, fixture)].idxmax() if len(non_captain) else None

    starting_sorted = starting_players.sort_values(['Position', f'{fixture} XP'], ascending=[True, False])
    gk_bench = bench_players_data[bench_players_data['Position'] == 'GK']
    outfield_bench = bench_players_data[bench_players_data['Position'] != 'GK'] \
        .sort_values(f'{fixture} XP', ascending=False)

    # Key probabilities for this fixture (%): goals, assists, clean sheet, defensive
    # contribution. DefCon is position-gated (the DEF/MID column that applies); a 0 or
    # missing value shows as '-'. XI (grouped by position) first, then the four bench.
    # Printed BEFORE the lineup so the XI you actually enter sits nearer the bottom.
    _pcols = [("1 Goal", f"{fixture} Score 1+"), ("2 Goals", f"{fixture} Score 2+"),
              ("1 Asst", f"{fixture} Assist"), ("2 Asst", f"{fixture} Assist 2+"),
              ("CleanSh", f"{fixture} Clean Sheet")]
    _dc = {"DEF": f"{fixture} Defensive Contribution - DEF",
           "MID": f"{fixture} Defensive Contribution - MID",
           "FWD": f"{fixture} Defensive Contribution - FWD"}
    if all(c in final_squad.columns for _, c in _pcols):
        def _prob_row(player):
            pos = str(player['Position'])
            vals = [player[c] for _, c in _pcols]
            dc = _dc.get(pos)
            vals.append(player[dc] if dc and dc in final_squad.columns else float('nan'))
            cells = "".join((f"{v * 100:>7.0f}%" if pd.notna(v) and v > 0 else f"{'-':>8}")
                            for v in vals)
            print(f"    {str(player['Player Name'])[:24]:<25}{pos:<5}{cells}")

        print(f"\nKEY PROBABILITIES - {fixture} (%):")
        print("    " + f"{'Player':<25}{'Pos':<5}"
              + "".join(f"{lab:>8}" for lab, _ in _pcols) + f"{'DefCon':>8}")
        for _, player in starting_sorted.iterrows():
            _prob_row(player)
        if len(bench_players_data):
            print("    ---- Bench ----")
            for _, player in pd.concat([gk_bench, outfield_bench]).iterrows():
                _prob_row(player)

    print(f"\n" + "=" * 80)
    print(f"OPTIMAL STARTING XI - FIXTURE {fixture_num} ({fixture})")
    print("=" * 80)

    formation_count = {
        'GK': len(starting_sorted[starting_sorted['Position'] == 'GK']),
        'DEF': len(starting_sorted[starting_sorted['Position'] == 'DEF']),
        'MID': len(starting_sorted[starting_sorted['Position'] == 'MID']),
        'FWD': len(starting_sorted[starting_sorted['Position'] == 'FWD'])
    }

    formation = f"{formation_count['GK']}-{formation_count['DEF']}-{formation_count['MID']}-{formation_count['FWD']}"
    print(f"Formation: {formation}")
    print()

    def _if_starts(player, points):
        """Not nailed: also show XP if he DOES start (XP scales linearly with start prob)."""
        sp = player.get(f'{fixture} Start')
        return f" ({points / sp:.2f} if starts)" if pd.notna(sp) and 0 < sp < 0.995 else ""

    def _bench_if_nailed(idx, player):
        """Bench player not nailed: would he make the XI if certain to start, and who would he replace?
        Re-picks the XI with his XP scaled to 100% (same picker and column as the real lineup)."""
        sp = player.get(f'{fixture} Start')
        if not (pd.notna(sp) and 0 < sp < 0.995):
            return ""
        col = lineup_col(final_squad, fixture)
        trial = final_squad.copy()
        trial.loc[idx, col] = float(player[col]) / float(sp)
        xi, _, _ = pure_xp_lineup(list(trial.index), trial, f'{fixture} XP', vice_cover=False)
        if idx not in xi:
            return " - stays on bench even at 100%"
        out = [i for i in starting_lineup if i not in xi]
        who = ", ".join(f"{final_squad.loc[i, 'Player Name']} ({final_squad.loc[i, col]:.2f})" for i in out)
        return f" - at 100% he STARTS, replacing {who}" if who else " - at 100% he STARTS"

    total_starting_points = 0
    captain_bonus = 0

    for pos in ['GK', 'DEF', 'MID', 'FWD']:
        pos_players = starting_sorted[starting_sorted['Position'] == pos]
        if len(pos_players) > 0:
            print(f"{pos}:")
            for idx, player in pos_players.iterrows():
                points = player[f'{fixture} XP']
                cost = player['Cost']
                team = player['Team']
                captain_mark = " (C)" if player['Is_Captain'] else (" (VC)" if idx == vice_captain_idx else "")
                start_prob = f" ({player[f'{fixture} Start']:.0%})" if f'{fixture} Start' in player else ""
                if_starts = _if_starts(player, points)
                total_starting_points += points
                if player['Is_Captain']:
                    captain_bonus += points

                print(f"  {player['Player Name']:<25} {team:<8} £{cost:.1f}m  {points:.2f} pts{start_prob}{captain_mark}{if_starts}")
            print()

    print("BENCH:")
    total_bench_value = 0

    for _, player in gk_bench.iterrows():
        points = player[f'{fixture} XP']
        total_bench_value += points
        start_prob = f" ({player[f'{fixture} Start']:.0%})" if f'{fixture} Start' in player else ""
        print(f"  GK  {player['Player Name']:<25} {player['Team']:<8} £{player['Cost']:.1f}m  {points:.2f} pts{start_prob}{_if_starts(player, points)}{_bench_if_nailed(_, player)}")
    for slot, (_, player) in enumerate(outfield_bench.iterrows(), start=1):
        points = player[f'{fixture} XP']
        total_bench_value += points
        start_prob = f" ({player[f'{fixture} Start']:.0%})" if f'{fixture} Start' in player else ""
        print(f"  {slot}.  {player['Player Name']:<25} {player['Team']:<8} £{player['Cost']:.1f}m  {points:.2f} pts{start_prob}{_if_starts(player, points)}{_bench_if_nailed(_, player)}")

    print(f"\nFIXTURE {fixture_num} SUMMARY:")
    print(f"  Starting XI Points: {total_starting_points + captain_bonus:.2f}")
    print(f"  Bench Points: {total_bench_value:.2f}")

    # Chip watch: what the chips would add if played on this fixture
    captain_name = (starting_players.loc[captain_idx, 'Player Name']
                    if captain_idx in starting_players.index else "?")
    print(f"  Chip watch: Bench Boost +{total_bench_value:.2f} pts | "
          f"Triple Captain +{captain_bonus:.2f} pts ({captain_name})")


def display_outgoing_start_warning(solutions, n_fixtures=3):
    """Loud flag when a player an option SELLS is under 100% to start any of F1..F{n_fixtures} —
    part of why the move scores well, and worth knowing before you click. Silent when every
    outgoing player is nailed (or the start columns are missing)."""
    rows = []
    for sol in solutions:
        out = sol['transfers_out']
        cols = [f"F{k} Start" for k in range(1, n_fixtures + 1) if f"F{k} Start" in out.columns]
        if not cols:
            continue
        for _, p in out.iterrows():
            probs = [float(p[c]) for c in cols]
            if any(pd.notna(v) and v < 0.995 for v in probs):
                cells = ", ".join(f"{c.split()[0]} {v:.0%}" for c, v in zip(cols, probs))
                rows.append(f"    Option {sol['solution_number']}: {p['Player Name']} ({p['Team']}) - {cells}")
    if rows:
        print("\n" + "!" * 78)
        print(f"  NOTE: you'd be SELLING a player who is NOT certain to start F1-F{n_fixtures}")
        print("\n".join(rows))
        print("!" * 78)


def main_multi_transfer_optimiser(excel_file="outputs/players_master.csv", max_transfers=2, num_fixtures=5,
                                  fixture_weights=None, show_current_analysis=True,
                                  additional_budget=0.0, bench_slot_weights=None, gk_bench_weights=None,
                                  force_exclude_players=None, force_include_players=None,
                                  tie_breaker=None, tie_break_mode='differential', xp_tolerance=0.5,
                                  ownership_league=None, num_solutions_display=3,
                                  show_all_details=False, show_detailed_f1=False, compact=False,
                                  compute_solutions=20, show_frequency_analysis=True,
                                  min_frequency=2, max_defensive_players_per_team=3,
                                  ownership_weights=None, reliability_weights=None,
                                  bank_lookahead_gws=None, lookahead_solutions=1, value_weight=0.0,
                                  plan_bench_boost=False, plan_triple_captain=False,
                                  min_f1_gain=0.0, min_total_gain=0.0, min_remaining_gain=0.0,
                                  wildcard_f1=False, vice_captain_cover=True, min_rebuy_gap=4):
    # Fixture weights come from the two components unless one is passed explicitly
    # (an explicit fixture_weights still wins, so old call sites keep working).
    if fixture_weights is None:
        fixture_weights = combine_fixture_weights(ownership_weights, reliability_weights, num_fixtures)

    if bench_slot_weights is None:
        bench_slot_weights = BENCH_SLOT_WEIGHTS

    if gk_bench_weights is None:
        gk_bench_weights = [0.05]
    gk_bench_weights = list(gk_bench_weights)
    gk_bench_weights += [gk_bench_weights[-1]] * max(0, num_fixtures - len(gk_bench_weights))   # pad short lists
    if len(fixture_weights) < num_fixtures:
        raise SystemExit(f"need {num_fixtures} fixture weights, got {len(fixture_weights)}")

    weights = fixture_weights[:num_fixtures]
    gk_bench_weights_used = gk_bench_weights[:num_fixtures]

    try:
        # Load current team
        current_team_names, gameweek = load_current_team(excel_file)
        current_team_names = resolve_squad_names(load_sheet(excel_file, 'Players')['Player Name'], current_team_names)

        if show_current_analysis:
            # Analyze current team
            current_team_df, current_points, analysis = analyse_current_team(
                excel_file, current_team_names, num_fixtures, fixture_weights,
                'Players', additional_budget
            )

            # Display current team analysis
            display_current_team_analysis(current_team_df, analysis, num_fixtures, weights)

        # Optimise transfers - get multiple solutions AND the finalised pool they index into
        # (departed dropped, fungible fillers collapsed, index reset). All displays below use
        # this df; reloading a fresh one would desync indices/names and blank the role table.
        result = optimise_transfers_multi(
            excel_file, current_team_names, max_transfers, num_fixtures,
            fixture_weights, 'Players', additional_budget, bench_slot_weights,
            gk_bench_weights_used, force_exclude_players, compute_solutions, max_defensive_players_per_team,
            force_include_players=force_include_players, tie_breaker=tie_breaker,
            tie_break_mode=tie_break_mode, xp_tolerance=xp_tolerance, ownership_league=ownership_league,
            value_weight=value_weight,
            plan_bench_boost=plan_bench_boost, plan_triple_captain=plan_triple_captain,
            min_f1_gain=min_f1_gain, min_total_gain=min_total_gain, min_remaining_gain=min_remaining_gain,
            wildcard_f1=wildcard_f1, vice_captain_cover=vice_captain_cover
        )
        all_solutions, df = result if result else (None, None)

        if not all_solutions:
            print("No solutions found!")
            return None

        # Current team indices, resolved against that same finalised pool
        current_team_indices = []
        for player_name in current_team_names:
            matches = df[df['Player Name'].str.strip() == player_name.strip()]
            if len(matches) == 0:
                matches = df[df['Player Name'].str.contains(player_name.strip(), case=False, na=False)]
            if len(matches) > 0:
                current_team_indices.append(matches.index[0])

        # Show frequency analysis if requested
        if show_frequency_analysis and len(all_solutions) > 1:
            fixtures = all_solutions[0]['fixtures']
            weights = all_solutions[0]['weights']
            frequency_analysis = analyse_transfer_frequency(all_solutions, fixtures, weights)
            display_transfer_frequency(frequency_analysis, min_frequency)
            display_squad_frequency(all_solutions, fixtures, weights, current_team_names)

        # Display summary of top N solutions only
        # Horizon table covers the whole pool; the detailed summaries below are capped.
        # HOLD baseline (0 transfers) so every option reads against doing nothing.
        hold_solution = None
        try:
            _fx = all_solutions[0]['fixtures']
            _base = all_solutions[0].get('baseline_result') or calculate_optimised_baseline(
                df, current_team_indices, _fx, all_solutions[0]['weights'],
                bench_slot_weights, gk_bench_weights_used, vice_captain_cover=vice_captain_cover)
            _weighted = _base[0] if _base else 0.0
            hold_solution = build_hold_pseudo_solution(
                df, current_team_indices, _fx, _weighted, bank=additional_budget,
                vice_captain_cover=vice_captain_cover)
        except Exception:
            hold_solution = None
        display_horizon_table(all_solutions, df, hold_solution=hold_solution)

        solutions_to_display = all_solutions[:num_solutions_display]
        display_multi_solution_summary(solutions_to_display, show_f1_breakdown=True,
                                       show_detailed_f1=show_detailed_f1,
                                       df=df, current_team_indices=current_team_indices, gameweek=gameweek)

        # compact=True cuts the two bulky blocks (per-player role table + the full DETAILED VIEW:
        # per-fixture grid, weekly totals, key-probs) — leaving the transfer summary (incl F1/F2/F3),
        # the horizon line, and the transfer-timing plan. show_all_details overrides compact.
        if not compact:
            for sol in solutions_to_display:
                print("\n" + "=" * 78)
                print(f"OPTION {sol['solution_number']} — per-player role over the horizon")
                print("=" * 78)
                display_role_frequency(sol, df, sol['fixtures'])

        # Display details for solutions if requested
        if show_all_details:
            for solution in solutions_to_display:
                display_solution_detail(solution, excel_file, current_team_names)
        elif not compact:
            # Just show details for the best solution
            print("\n" + "=" * 100)
            if len(solutions_to_display) > 1:
                print(f"Showing detailed view for OPTION 1 only. Set show_all_details=True to see all "
                      f"{len(solutions_to_display)} options.")
            display_solution_detail(solutions_to_display[0], excel_file, current_team_names)

        # Transfer-timing plan (bank now vs move now) — printed LAST so it's the final takeaway.
        # Starting free transfers = max_transfers (your GW1 FTs); the plan accrues +1 each GW after.
        if bank_lookahead_gws:
            transfer_timing_check(excel_file, current_team_names, bank_lookahead_gws,
                                  additional_budget, max_transfers,
                                  bench_slot_weights=bench_slot_weights,
                                  gk_bench_weights=gk_bench_weights_used,
                                  max_def_per_team=max_defensive_players_per_team,
                                  num_fixtures=num_fixtures, ownership_weights=ownership_weights,
                                  reliability_weights=reliability_weights,
                                  min_f1_gain=min_f1_gain, min_total_gain=min_total_gain,
                                  min_remaining_gain=min_remaining_gain,
                                  lookahead_solutions=lookahead_solutions,
                                  force_exclude_players=force_exclude_players,
                                  force_include_players=force_include_players,
                                  min_rebuy_gap=min_rebuy_gap)

        # This week's moves last, then the loud flag on any outgoing player under 100% to start F1-F3
        display_transfer_recap(solutions_to_display, num_fixtures=num_fixtures)
        display_outgoing_start_warning(solutions_to_display)

        return all_solutions

    except FileNotFoundError:
        print(f"Error: Could not find {excel_file}")
        print("Please make sure the Excel file is in the same directory as this script.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def _live_run():   # the weekly call - edit the arguments below; runs only when this file is executed, not on import
    return main_multi_transfer_optimiser(
        excel_file="outputs/players_master.csv",
        max_transfers=1,
        additional_budget=0.2,
        num_fixtures=NUM_FIXTURES,
        compute_solutions=1,
        num_solutions_display=1,
        # bank_lookahead_gws=3,
        # lookahead_solutions=2,
        # Timing plan: GWs before a player it sold can be bought back (or a signing sold again). 4 = default.
        # min_rebuy_gap=4,
        # Weighted-XP charged per £1.0m of squad value: prefers cheaper squads/transfers, trading XP for
        # bank at this rate. 0.0 = pure XP (off). e.g. 1.0 -> accept 0.5 lower weighted XP to save £0.5m.
        # value_weight=1.0,
        # How fast the squad churns
        ownership_weights=OWNERSHIP_WEIGHTS,       # 0.92/wk, defined with NUM_FIXTURES
        # ownership_weights=[1.0, 0.95, 0.90, 0.86, 0.81, 0.77, 0.74, 0.70, 0.66, 0.63, 0.60, 0.57, 0.54, 0.51, 0.49],
        # How much the projection is trusted
        reliability_weights=RELIABILITY_WEIGHTS,   # F1-F8 measured 2026-12-10; F9+ extend at -0.025/wk
        bench_slot_weights=(0.25, 0.05, 0.01),
        # bench_slot_weights=[(1.0, 1.0, 1.0)] + [(0.25, 0.05, 0.01)]*14,
        # bench_slot_weights=[(0.25, 0.05, 0.01)] * 2 + [(0.3, 0.1, 0.05)] * 2 + [(0.35, 0.15, 0.1)] * 11,
        # bench_slot_weights=[(0.35, 0.10, 0.02)] * 2 + [(0.40, 0.20, 0.05)] * 2 + [(0.45, 0.25, 0.08)] * 11,
        # bench_slot_weights=(0.15, 0.001, 0.001),
        # bench_slot_weights=(0.001, 0.001, 0.001),
        # gk_bench_weights=[0.001]*15,
        gk_bench_weights=[0.05]*15,
        # gk_bench_weights=[1.0] + [0.01]*14,
        max_defensive_players_per_team=3,
        show_all_details=False,
        show_detailed_f1=False,
        show_current_analysis=False,
        # compact=True,
        min_f1_gain=0.1,
        min_total_gain=1.0,
        min_remaining_gain=1.0,
        # force_exclude_players=[],
        # force_include_players=[],
        # tie_breaker="ownership",
        # tie_break_mode="differential",
        # xp_tolerance=1.0,
        # ownership_league=284555,    # mini-league id: 284555 mZAnsi High Roller (92), 1758497 Harry Gray's Anatomy (3); None = global FPL. Refresh with tools/league_differentials.py --league ID
        # plan_bench_boost=True,
        # plan_triple_captain=True,
        # wildcard_f1=True,
    )


if __name__ == "__main__":
    result = _live_run()
