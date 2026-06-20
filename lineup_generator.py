import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from ortools.linear_solver import pywraplp
import random

class LineupGenerator:
    """
    Builds valid DFS lineups with constraint enforcement
    and multi-entry portfolio generation
    """
    
    def __init__(self, df: pd.DataFrame, salary_cap: int = 60000, salary_floor: int = 59000):
        self.df = df.copy()
        self.salary_cap = salary_cap
        self.salary_floor = salary_floor
        self.roster_slots = ["PG1", "PG2", "SG1", "SG2", "SF1", "SF2", "PF1", "PF2", "C"]
        self.max_players_per_team = 4
        
    def is_valid_position_match(self, position: str, slot: str) -> bool:
        """Check if player position matches roster slot"""
        pos_parts = str(position).split("/")
        slot_pos = slot[:2]  # PG1 -> PG, SG2 -> SG, etc.
        
        return any(p.strip() == slot_pos for p in pos_parts)
    
    def solve_optimal_lineup(self, score_dict: Dict[str, float]) -> Optional[pd.DataFrame]:
        """Use OR-Tools to solve for optimal lineup"""
        solver = pywraplp.Solver.CreateSolver('SCIP')
        if not solver:
            return None
        
        # Create variables
        variables = {}
        for i, row in self.df.iterrows():
            for slot in self.roster_slots:
                if self.is_valid_position_match(row['Position'], slot):
                    var_name = f"{row['Name']}_{slot}"
                    variables[(i, slot)] = solver.IntVar(0, 1, var_name)
        
        # Salary constraints
        salary_expr = sum(
            variables[(i, slot)] * self.df.loc[i, 'Salary']
            for i, slot in variables.keys()
        )
        solver.Add(salary_expr <= self.salary_cap)
        solver.Add(salary_expr >= self.salary_floor)
        
        # Hard punt limits
        solver.Add(
            sum(variables[(i, slot)] 
                for i, slot in variables.keys() 
                if self.df.loc[i, 'Salary'] <= 4000) <= 1
        )
        solver.Add(
            sum(variables[(i, slot)] 
                for i, slot in variables.keys() 
                if self.df.loc[i, 'Salary'] <= 4500) <= 2
        )
        
        # Max players per team
        for team in self.df['Team'].unique():
            team_indices = self.df[self.df['Team'] == team].index
            solver.Add(
                sum(variables[(i, slot)] 
                    for i, slot in variables.keys() 
                    if i in team_indices) <= self.max_players_per_team
            )
        
        # Exactly one player per slot
        for slot in self.roster_slots:
            solver.Add(
                sum(variables[(i, slot)] 
                    for i, slot in variables.keys() 
                    if slot == slot) == 1
            )
        
        # Each player used at most once
        for i in self.df.index:
            solver.Add(
                sum(variables[(i, slot)] 
                    for i, slot in variables.keys() 
                    if i == i) <= 1
            )
        
        # Objective: maximize score
        objective = solver.Objective()
        for (i, slot), var in variables.items():
            player_name = self.df.loc[i, 'Name']
            score = score_dict.get(player_name, 0)
