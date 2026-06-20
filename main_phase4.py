import os
import pandas as pd
from typing import Any, List
from dotenv import load_dotenv
from ortools.linear_solver import pywraplp

load_dotenv()

FILE_PATH = "data.csv"
CONTEXT_PATH = "starter_context.csv"
SALARY_CAP = 60000
SALARY_FLOOR = 55000

# FanDuel NBA Classic — 9 slots in display order
SLOT_ORDER = ["PG", "PG", "SG", "SG", "SF", "SF", "PF", "PF", "C"]

SLOT_ELIGIBILITY = {
    "PG": ["PG"],
    "SG": ["SG"],
    "SF": ["SF"],
    "PF": ["PF"],
    "C":  ["C"],
}


def _safe_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return 0.0
        return float(str(value).replace("$", "").replace(",", ""))
    except:
        return 0.0


def get_eligible_positions(row: pd.Series) -> List[str]:
    pos_str = str(row.get("Roster Position") or row.get("Position") or "")
    return [p.strip() for p in pos_str.split("/") if p.strip()]


def load_and_clean_slate() -> pd.DataFrame:
    if not os.path.exists(FILE_PATH):
        raise SystemExit("Missing data.csv — export your FanDuel slate first.")

    df = pd.read_csv(FILE_PATH)

    if "Nickname" in df.columns:
        df["Name"] = df["Nickname"]

    # ── Remove OUT players BEFORE renaming columns ─────────────────────────
    # FanDuel marks confirmed-out players with "O" in the Injury Indicator column.
    # We check this FIRST before any renaming so we don't lose the column reference.
    if "Injury Indicator" in df.columns:
        out_mask = df["Injury Indicator"].astype(str).str.strip().str.upper() == "O"
        removed  = df[out_mask]["Name"].tolist()
        if removed:
            print(f"  🚫 Removed {len(removed)} OUT player(s): {removed}")
        df = df[~out_mask].copy()

    # Normalize remaining column names
    aliases = {"Pos": "Position", "Tm": "Team", "Injury Indicator": "Status"}
    for k, v in aliases.items():
        if k in df.columns and v not in df.columns:
            df[v] = df[k]

    df["Salary"] = df["Salary"].apply(_safe_float)
    df["FPPG"]   = df["FPPG"].apply(_safe_float)

    # Merge starter/injury context from scraper
    if os.path.exists(CONTEXT_PATH):
        context_df = pd.read_csv(CONTEXT_PATH)
        merge_cols = [c for c in ["Name", "StarterFlag", "ConfirmedStarterFlag", "OutFlag"]
                      if c in context_df.columns]
        df = df.merge(context_df[merge_cols], on="Name", how="left")
    else:
        print("[WARN] No starter_context.csv — running without scraper data.")

    for col in ["StarterFlag", "ConfirmedStarterFlag", "OutFlag"]:
        if col not in df.columns:
            df[col] = 0
        else:
            df[col] = df[col].fillna(0).astype(int)

    pre = len(df)
    df  = df[df["OutFlag"] != 1].copy()
    df  = df[df["FPPG"] >= 1.0].copy()
    df  = df[df["Salary"] >= 3000].copy()
    df  = df[df["Position"].notna()].copy()
    df  = df[df["Id"].notna()].copy()

    df["_eligible_positions"] = df.apply(get_eligible_positions, axis=1)
    df = df[df["_eligible_positions"].map(len) > 0].copy()

    print(f"✅ Player pool: {len(df)} eligible ({pre - len(df)} removed by filters)")

    if len(df) < 9:
        raise SystemExit(f"CRITICAL: Only {len(df)} players after filtering. Need at least 9.")

    # ── Matchup grades ────────────────────────────────────────────────────────
    try:
        from matchup_scraper import add_matchup_grades
        df = add_matchup_grades(df)
    except Exception as e:
        print(f"  [WARN] Matchup grading skipped: {e}")
        df["MatchupGrade"] = 5.0
        df["MatchupLabel"] = ""

    return df


def score_player_ace_mode(row: pd.Series, df: pd.DataFrame) -> float:
    base = row["FPPG"]
    if base <= 0:
        return 0.0

    salary_k     = max(row["Salary"] / 1000, 1.0)
    value_factor = base / salary_k
    confirmed    = row.get("ConfirmedStarterFlag", 0)
    starter      = row.get("StarterFlag", 0)

    # ── Layer 1: Starter trust multiplier ────────────────────────────────────
    if confirmed == 1:
        trust = 1.30    # confirmed starter: 30% ceiling boost
    elif starter == 1:
        trust = 1.10    # projected starter: 10% boost
    else:
        trust = 1.0

    # ── Layer 2: Value score (FPPG per $1k) ──────────────────────────────────
    # ── Layer 3: Leverage boost (low ownership + high projection = GPP edge) ─
    leverage_boost = row.get("LeverageScore", 0) * 0.5

    # ── Layer 4: Matchup bonus (-2.0 to +2.0) ─────────────────────────────────
    # Grade 10 = dream matchup → +2.0
    # Grade 5  = neutral       → 0.0
    # Grade 0  = tough matchup → -2.0
    matchup_grade = float(row.get("MatchupGrade") or 5.0)
    matchup_bonus = (matchup_grade - 5.0) * 0.4

    ace = (base * trust) + (value_factor * 2.0) + leverage_boost + matchup_bonus

    # ── Soft stability penalty for unknowns on informed slates ───────────────
    scraper_ran = df["StarterFlag"].sum() > 0
    if scraper_ran and starter == 0 and confirmed == 0 and base < 15:
        ace *= 0.85

    return round(ace, 2)


def optimize_single_lineup(df: pd.DataFrame, floor: int = SALARY_FLOOR) -> pd.DataFrame:
    for attempt_floor in [floor, floor - 5000, floor - 10000, 44000]:
        result = _solve_single(df, attempt_floor)
        if not result.empty:
            print(f"  Emergency lineup solved at ${attempt_floor:,} floor.")
            return result
    return pd.DataFrame()


def _solve_single(df: pd.DataFrame, floor: int) -> pd.DataFrame:
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if not solver:
        return pd.DataFrame()

    assign = {}
    for slot_idx, slot_pos in enumerate(SLOT_ORDER):
        eligible = SLOT_ELIGIBILITY[slot_pos]
        for player_idx in df.index:
            if any(p in eligible for p in df.loc[player_idx, "_eligible_positions"]):
                assign[(player_idx, slot_idx)] = solver.BoolVar(f"a_{player_idx}_{slot_idx}")

    for slot_idx in range(len(SLOT_ORDER)):
        slot_vars = [v for (pi, si), v in assign.items() if si == slot_idx]
        if not slot_vars:
            return pd.DataFrame()
        solver.Add(solver.Sum(slot_vars) == 1)

    for player_idx in df.index:
        pvars = [v for (pi, si), v in assign.items() if pi == player_idx]
        if pvars:
            solver.Add(solver.Sum(pvars) <= 1)

    selected = {}
    for player_idx in df.index:
        pvars = [v for (pi, si), v in assign.items() if pi == player_idx]
        if pvars:
            s = solver.BoolVar(f"s_{player_idx}")
            solver.Add(s == solver.Sum(pvars))
            selected[player_idx] = s

    salary_expr = solver.Sum(selected[i] * int(df.loc[i, "Salary"]) for i in selected)
    solver.Add(salary_expr <= SALARY_CAP)
    solver.Add(salary_expr >= floor)

    for team in df["Team"].unique():
        tidxs = [i for i in df.index if df.loc[i, "Team"] == team and i in selected]
        if tidxs:
            solver.Add(solver.Sum(selected[i] for i in tidxs) <= 4)

    solver.Maximize(solver.Sum(selected[i] * float(df.loc[i, "AceScore"]) for i in selected))
    solver.SetTimeLimit(15000)

    status = solver.Solve()
    if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        chosen   = [i for i in selected if selected[i].solution_value() > 0.5]
        result   = df.loc[chosen].copy()
        slot_map = {pi: si for (pi, si), v in assign.items()
                    if pi in chosen and v.solution_value() > 0.5}
        result["_assigned_slot_idx"] = result.index.map(slot_map)
        return result
    return pd.DataFrame()
