"""
matchup_scraper.py — Live defensive matchup intelligence.

Pulls real NBA stats from public APIs:
  • Player positions   → ESPN public API
  • Player game logs   → NBA.com stats API
  • Calculates: avg FanDuel FP each team allows per position (PG/SG/SF/PF/C)
  • Grades each player 0–10  (10 = dream matchup, 0 = nightmare)

Caches results locally so we don't re-pull on every run.
"""

import os
import time
import requests
import pandas as pd
import numpy as np

# ── Config ─────────────────────────────────────────────────────────────────────
SEASON           = "2025-26"
POSITION_CACHE   = "player_positions_cache.csv"   # ESPN roster data
DEFENSE_CACHE    = "defense_vs_position.csv"       # Team FP-allowed by position
POSITION_CACHE_H = 24    # refresh positions every 24 hours
DEFENSE_CACHE_H  = 6     # refresh defense data every 6 hours

FD_WEIGHTS = {"PTS": 1.0, "AST": 1.5, "REB": 1.2, "STL": 3.0, "BLK": 3.0, "TOV": -1.0}

# Required headers for NBA.com stats API (strict about these)
NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
    "DNT": "1",
}

# Normalize ESPN/various position strings to FanDuel slot names
POS_NORMALIZE = {
    "PG": "PG", "SG": "SG", "SF": "SF", "PF": "PF", "C": "C",
    "G": "SG", "F": "SF", "G-F": "SF", "F-G": "SF",
    "C-F": "C", "F-C": "PF", "C-PF": "C", "PF-C": "PF",
    "PG-SG": "PG", "SG-PG": "SG", "SF-PF": "SF", "PF-SF": "PF",
}

# ── Fallback data — used when network unavailable ───────────────────────────────
# These are rough season 2024-25 rankings (1 = worst defense = best matchup for DFS)
# Updated manually when you can't pull live data
FALLBACK_WEAK_VS_POS = {
    "PG": ["WAS", "CHA", "DET", "UTA", "MEM"],
    "SG": ["WAS", "CHA", "DET", "IND", "UTA"],
    "SF": ["WAS", "CHA", "DET", "UTA", "MEM"],
    "PF": ["WAS", "CHA", "DET", "UTA", "ATL"],
    "C":  ["WAS", "CHA", "DET", "UTA", "MEM"],
}
FALLBACK_STRONG_DEFENSE = {"MIL", "BOS", "CLE", "IND", "NYK", "MIN", "OKC"}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _is_cache_fresh(path: str, max_hours: float) -> bool:
    if not os.path.exists(path):
        return False
    age_hours = (time.time() - os.path.getmtime(path)) / 3600
    return age_hours < max_hours


def _calc_fd_fp(row: pd.Series) -> float:
    return sum(float(row.get(col) or 0) * w for col, w in FD_WEIGHTS.items())


def _get_opponent(matchup: str, team: str) -> str | None:
    """Parse opponent from NBA.com MATCHUP string: 'LAL vs. GSW' or 'LAL @ GSW'."""
    for sep in [" vs. ", " @ "]:
        if sep in str(matchup):
            a, b = str(matchup).split(sep, 1)
            return b.strip() if a.strip() == team else a.strip()
    return None


def _normalize_pos(raw: str) -> str | None:
    key = str(raw).upper().strip()
    return POS_NORMALIZE.get(key)


# ── Data Fetchers ──────────────────────────────────────────────────────────────

def fetch_player_positions() -> dict:
    """
    Pull all active NBA player positions from ESPN's public API.
    Returns: {player_full_name: position_abbrev}
    Cached to POSITION_CACHE.
    """
    if _is_cache_fresh(POSITION_CACHE, POSITION_CACHE_H):
        df = pd.read_csv(POSITION_CACHE)
        return dict(zip(df["Name"], df["Position"]))

    print("  📊 Fetching player positions from ESPN...")
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/athletes"
        resp = requests.get(url, params={"limit": 1000, "active": "true"}, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        positions = {}
        for item in data.get("items", []):
            name = item.get("fullName") or item.get("displayName", "")
            pos  = item.get("position", {}).get("abbreviation", "")
            if name and pos:
                positions[name] = pos

        if positions:
            cache_df = pd.DataFrame(
                [{"Name": k, "Position": v} for k, v in positions.items()]
            )
            cache_df.to_csv(POSITION_CACHE, index=False)
            print(f"  ✅ ESPN: cached {len(positions)} player positions.")
            return positions

    except Exception as e:
        print(f"  [WARN] ESPN position fetch failed: {e}")

    return {}


def fetch_game_logs(season: str = SEASON) -> pd.DataFrame | None:
    """
    Pull every player game log for the season from NBA.com stats API.
    Returns DataFrame with columns including PLAYER_NAME, TEAM_ABBREVIATION,
    MATCHUP, PTS, AST, REB, STL, BLK, TOV.
    """
    print("  📊 Fetching player game logs from NBA.com (may take 10–20s)...")
    try:
        url = "https://stats.nba.com/stats/leaguegamelog"
        params = {
            "Counter": 0, "DateFrom": "", "DateTo": "",
            "Direction": "DESC", "LeagueID": "00",
            "PlayerOrTeam": "P", "Season": season,
            "SeasonType": "Regular Season", "Sorter": "DATE",
        }
        resp = requests.get(url, params=params, headers=NBA_HEADERS, timeout=45)
        resp.raise_for_status()

        result_sets = resp.json()["resultSets"][0]
        df = pd.DataFrame(result_sets["rowSet"], columns=result_sets["headers"])
        print(f"  ✅ NBA.com: {len(df):,} player-game rows retrieved.")
        return df

    except Exception as e:
        print(f"  [WARN] NBA.com game log fetch failed: {e}")
        return None


# ── Core Calculation ───────────────────────────────────────────────────────────

def build_defense_table(
    game_df: pd.DataFrame,
    positions_dict: dict,
    slate_positions: dict | None = None,
) -> pd.DataFrame | None:
    """
    Given player game logs + position lookup, calculate:
        avg FanDuel FP each TEAM's defense allows to each position.

    Returns DataFrame:
        Team | PG_FP_Allowed | SG_FP_Allowed | SF_FP_Allowed | PF_FP_Allowed | C_FP_Allowed
    """
    # Merge position lookups: ESPN is primary, slate positions as fallback
    pos_lookup = {**positions_dict}
    if slate_positions:
        # Only fill in gaps (don't overwrite ESPN data)
        for name, pos in slate_positions.items():
            if name not in pos_lookup:
                pos_lookup[name] = pos

    # Calculate FD FP for each game row
    for col in FD_WEIGHTS:
        if col not in game_df.columns:
            game_df[col] = 0
        game_df[col] = pd.to_numeric(game_df[col], errors="coerce").fillna(0)

    game_df = game_df.copy()
    game_df["FD_FP"] = game_df.apply(_calc_fd_fp, axis=1)

    # Parse opponent team from MATCHUP column
    game_df["OPP"] = game_df.apply(
        lambda r: _get_opponent(r.get("MATCHUP", ""), r.get("TEAM_ABBREVIATION", "")),
        axis=1,
    )

    # Assign position from lookup
    game_df["POSITION"] = game_df["PLAYER_NAME"].map(pos_lookup)
    game_df["POSITION"] = game_df["POSITION"].apply(
        lambda p: _normalize_pos(p) if pd.notna(p) else None
    )

    # Filter to core positions + valid opponent
    game_df = game_df[game_df["POSITION"].isin(["PG", "SG", "SF", "PF", "C"])]
    game_df = game_df.dropna(subset=["OPP", "POSITION"])

    if len(game_df) < 100:
        print(f"  [WARN] Only {len(game_df)} rows after position join — data too sparse.")
        return None

    # Aggregate: OPP = the defending team; avg FP allowed to each attacking position
    pivot = (
        game_df.groupby(["OPP", "POSITION"])["FD_FP"]
        .mean()
        .unstack(fill_value=None)
        .reset_index()
        .rename(columns={"OPP": "Team"})
    )

    for pos in ["PG", "SG", "SF", "PF", "C"]:
        col = f"{pos}_FP_Allowed"
        if pos in pivot.columns:
            pivot.rename(columns={pos: col}, inplace=True)
        else:
            pivot[col] = np.nan

    keep = ["Team"] + [f"{p}_FP_Allowed" for p in ["PG", "SG", "SF", "PF", "C"]]
    return pivot[keep]


# ── Main Entry Points ──────────────────────────────────────────────────────────

def load_defense_data(season: str = SEASON, slate_df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """
    Returns the defense-vs-position table (30 rows, one per team).
    Pulls live if cache is stale; otherwise uses cached file.
    """
    if _is_cache_fresh(DEFENSE_CACHE, DEFENSE_CACHE_H):
        print("  📋 Using cached defensive matchup data.")
        return pd.read_csv(DEFENSE_CACHE)

    # Build slate position lookup as fallback supplement
    slate_positions = {}
    if slate_df is not None:
        for _, row in slate_df.iterrows():
            name = str(row.get("Name", "") or "")
            pos  = str(row.get("Position", "") or "").split("/")[0].strip()
            if name and pos:
                slate_positions[name] = pos

    positions_dict = fetch_player_positions()
    time.sleep(0.5)
    game_logs = fetch_game_logs(season)

    if game_logs is None:
        print("  [WARN] Could not build defensive table — falling back to static data.")
        return None

    defense_df = build_defense_table(game_logs, positions_dict, slate_positions)

    if defense_df is not None:
        defense_df.to_csv(DEFENSE_CACHE, index=False)
        print(f"  ✅ Defense table built and cached: {DEFENSE_CACHE}")

    return defense_df


def add_matchup_grades(df: pd.DataFrame, season: str = SEASON) -> pd.DataFrame:
    """
    Main entry point. Adds two columns to the player DataFrame:
        MatchupGrade  — 0.0 to 10.0 (10 = dream matchup)
        MatchupLabel  — "🔥 Dream", "✅ Good", "⚠️ Tough", or ""

    A grade of 5.0 is neutral (league average for that position).
    """
    print("\n── Matchup Analysis ─────────────────────────────────────────────────")
    defense_df = load_defense_data(season, slate_df=df)

    if defense_df is None or defense_df.empty:
        return _apply_fallback_grades(df)

    df = df.copy()
    grades = []

    for _, row in df.iterrows():
        opp = str(row.get("Opponent", "") or "").strip().upper()

        # Primary position for matchup lookup
        eligible_pos = row.get("_eligible_positions") or []
        if isinstance(eligible_pos, list) and eligible_pos:
            primary = eligible_pos[0]
        else:
            primary = str(row.get("Position", "")).split("/")[0].strip().upper()

        primary = _normalize_pos(primary)
        col     = f"{primary}_FP_Allowed" if primary else None

        if not opp or not col:
            grades.append(5.0)
            continue

        # Match opponent row in defense table
        opp_row = defense_df[defense_df["Team"].str.upper() == opp]

        if opp_row.empty or col not in opp_row.columns:
            grades.append(5.0)
            continue

        fp_allowed = opp_row[col].values[0]
        if pd.isna(fp_allowed):
            grades.append(5.0)
            continue

        # Percentile rank: 100% = worst defense (most FP allowed) = best DFS matchup
        league_vals = defense_df[col].dropna()
        if len(league_vals) < 5:
            grades.append(5.0)
            continue

        pct   = float(np.sum(league_vals <= fp_allowed) / len(league_vals))
        grade = round(pct * 10, 1)
        grades.append(grade)

    df["MatchupGrade"] = grades
    df["MatchupLabel"] = df["MatchupGrade"].apply(
        lambda g: "🔥 Dream" if g >= 8.0 else (
            "✅ Good"  if g >= 6.5 else (
            "⚠️  Tough" if g <= 3.0 else ""
        ))
    )

    # ── Print highlights ────────────────────────────────────────────────────
    dream = df[df["MatchupGrade"] >= 8.0].sort_values("MatchupGrade", ascending=False)
    if not dream.empty:
        print("\n  🔥 Dream Matchup Players Tonight:")
        print(f"  {'Name':<24} {'Pos':<6} {'Opp':<5} {'Grade':>6}  {'FPPG':>6}  {'Salary':>7}")
        print(f"  {'─'*24} {'─'*6} {'─'*5} {'─'*6}  {'─'*6}  {'─'*7}")
        for _, p in dream.head(12).iterrows():
            print(f"  {str(p['Name']):<24} {str(p.get('Position','')):<6} "
                  f"{str(p.get('Opponent','')):<5} {p['MatchupGrade']:>5.1f}/10  "
                  f"{p['FPPG']:>6.1f}  ${int(p['Salary']):>6,}")

    tough = df[df["MatchupGrade"] <= 3.0].sort_values("MatchupGrade")
    if not tough.empty:
        print(f"\n  ⚠️  Tough Matchup Players to Fade:")
        print(f"  {'Name':<24} {'Pos':<6} {'Opp':<5} {'Grade':>6}  {'FPPG':>6}")
        print(f"  {'─'*24} {'─'*6} {'─'*5} {'─'*6}  {'─'*6}")
        for _, p in tough.head(8).iterrows():
            print(f"  {str(p['Name']):<24} {str(p.get('Position','')):<6} "
                  f"{str(p.get('Opponent','')):<5} {p['MatchupGrade']:>5.1f}/10  "
                  f"{p['FPPG']:>6.1f}")

    print()
    return df


def _apply_fallback_grades(df: pd.DataFrame) -> pd.DataFrame:
    """
    When live data is unavailable, fall back to hardcoded team vulnerability data.
    Grades:
        8.0 — opponent is in bottom-5 for that position
        5.0 — neutral
        3.0 — opponent is a known elite defense
    """
    print("  [NOTE] Using static fallback matchup grades (no live data available).")
    df = df.copy()

    def _grade(row):
        pos = str(row.get("Position", "")).split("/")[0].upper()
        opp = str(row.get("Opponent", "")).strip().upper()
        if opp in FALLBACK_WEAK_VS_POS.get(pos, []):
            return 8.0
        if opp in FALLBACK_STRONG_DEFENSE:
            return 3.0
        return 5.0

    df["MatchupGrade"] = df.apply(_grade, axis=1)
    df["MatchupLabel"] = df["MatchupGrade"].apply(
        lambda g: "🔥 Dream" if g >= 8.0 else ("⚠️  Tough" if g <= 3.0 else "")
    )
    return df


# ── CLI usage (run standalone to pre-warm cache) ───────────────────────────────
if __name__ == "__main__":
    print("Warming matchup cache...")
    pos = fetch_player_positions()
    print(f"Positions loaded: {len(pos)}")
    logs = fetch_game_logs()
    if logs is not None:
        tbl = build_defense_table(logs, pos)
        if tbl is not None:
            tbl.to_csv(DEFENSE_CACHE, index=False)
            print(f"\nDefense table (sample):")
            print(tbl.sort_values("PG_FP_Allowed", ascending=False).head(10).to_string(index=False))
