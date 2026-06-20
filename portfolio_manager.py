"""
Portfolio Manager — FanDuel NBA Classic 9-slot model
Slots in FanDuel display order: PG, PG, SG, SG, SF, SF, PF, PF, C
"""

import pandas as pd
from typing import List, Dict
from ortools.linear_solver import pywraplp

SALARY_CAP = 60000

SLOT_ORDER = ["PG", "PG", "SG", "SG", "SF", "SF", "PF", "PF", "C"]
SLOT_ELIGIBILITY = {
    "PG": ["PG"],
    "SG": ["SG"],
    "SF": ["SF"],
    "PF": ["PF"],
    "C":  ["C"],
}


class PortfolioManager:

    def __init__(self, df: pd.DataFrame, num_lineups: int = 20, exposure_cap: float = 0.65):
        self.df           = df.copy()
        self.num_lineups  = num_lineups
        self.exposure_cap = exposure_cap
        self._run_diagnostics()

    def _run_diagnostics(self):
        print("  📋 Slot eligibility check:")
        for slot_pos, eligible in SLOT_ELIGIBILITY.items():
            count  = sum(1 for _, row in self.df.iterrows()
                         if any(p in eligible for p in row["_eligible_positions"]))
            needed = SLOT_ORDER.count(slot_pos)
            status = "✅" if count >= needed else "❌"
            print(f"     {status} {slot_pos} ×{needed}: {count} eligible")
        print()

    def build_portfolio(self, _dummy, _df) -> List[pd.DataFrame]:
        portfolio    = []
        player_usage = {row["Id"]: 0 for _, row in self.df.iterrows()}
        floor_ladder = [55000, 53000, 51000, 49000, 47000]

        for i in range(self.num_lineups):
            lineup = None
            for floor in floor_ladder:
                lineup = self._solve_iteration(portfolio, player_usage, floor)
                if not lineup.empty:
                    break

            if lineup is not None and not lineup.empty:
                portfolio.append(lineup)
                for p_id in lineup["Id"]:
                    player_usage[p_id] = player_usage.get(p_id, 0) + 1
                sal = int(lineup["Salary"].sum())
                top = lineup.nlargest(1, "AceScore")["Name"].values[0]
                print(f"  ✅ Lineup {i+1:>2} | ${sal:,} | {top}")
            else:
                print(f"  ⚠️  Lineup {i+1}: Could not solve. Skipping.")

        return portfolio

    def _solve_iteration(self, portfolio, usage, floor) -> pd.DataFrame:
        solver = pywraplp.Solver.CreateSolver("SCIP")
        if not solver:
            return pd.DataFrame()

        df = self.df

        # Assignment variables: (player_idx, slot_index) -> binary
        assign: Dict = {}
        for slot_idx, slot_pos in enumerate(SLOT_ORDER):
            eligible = SLOT_ELIGIBILITY[slot_pos]
            for player_idx in df.index:
                if any(p in eligible for p in df.loc[player_idx, "_eligible_positions"]):
                    assign[(player_idx, slot_idx)] = solver.BoolVar(
                        f"a_{player_idx}_{slot_idx}"
                    )

        # Each slot filled by exactly 1 player
        for slot_idx in range(len(SLOT_ORDER)):
            slot_vars = [v for (pi, si), v in assign.items() if si == slot_idx]
            if not slot_vars:
                return pd.DataFrame()
            solver.Add(solver.Sum(slot_vars) == 1)

        # Each player fills at most 1 slot
        for player_idx in df.index:
            pvars = [v for (pi, si), v in assign.items() if pi == player_idx]
            if pvars:
                solver.Add(solver.Sum(pvars) <= 1)

        # Selection indicators
        selected: Dict = {}
        for player_idx in df.index:
            pvars = [v for (pi, si), v in assign.items() if pi == player_idx]
            if pvars:
                sel = solver.BoolVar(f"s_{player_idx}")
                solver.Add(sel == solver.Sum(pvars))
                selected[player_idx] = sel

        # Salary
        salary_expr = solver.Sum(
            selected[idx] * int(df.loc[idx, "Salary"]) for idx in selected
        )
        solver.Add(salary_expr <= SALARY_CAP)
        solver.Add(salary_expr >= floor)

        # Max 4 per team
        for team in df["Team"].unique():
            tidxs = [idx for idx in df.index
                     if df.loc[idx, "Team"] == team and idx in selected]
            if tidxs:
                solver.Add(solver.Sum(selected[idx] for idx in tidxs) <= 4)

        # Uniqueness: differ by at least 2 players from every prior lineup
        for prev in portfolio:
            prev_idxs = [idx for idx in df.index
                         if df.loc[idx, "Id"] in prev["Id"].values and idx in selected]
            if prev_idxs:
                solver.Add(solver.Sum(selected[idx] for idx in prev_idxs) <= 7)

        # Objective: AceScore with exposure penalty
        n_built = len(portfolio)
        obj     = solver.Objective()
        for player_idx in selected:
            p_id      = df.loc[player_idx, "Id"]
            base      = float(df.loc[player_idx, "AceScore"])
            cur_exp   = (usage.get(p_id, 0) / max(n_built, 1)) if n_built > 0 else 0.0
            penalty   = max(0.0, (cur_exp - self.exposure_cap) * 30) if n_built > 0 else 0.0
            obj.SetCoefficient(selected[player_idx], base - penalty)
        obj.SetMaximization()

        solver.SetTimeLimit(10000)
        status = solver.Solve()

        if status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
            chosen   = [idx for idx in selected if selected[idx].solution_value() > 0.5]
            result   = df.loc[chosen].copy()
            slot_map = {pi: si for (pi, si), v in assign.items()
                        if pi in chosen and v.solution_value() > 0.5}
            result["_assigned_slot_idx"] = result.index.map(slot_map)
            return result

        return pd.DataFrame()
