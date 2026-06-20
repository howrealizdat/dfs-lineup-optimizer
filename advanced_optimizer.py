import pandas as pd
import numpy as np
from typing import List, Dict

class AdvancedOptimizer:
    """
    Strategic engine for predicting ownership, identifying leverage opportunities,
    and calculating correlation boosts for game stacks.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def calculate_ownership_and_leverage(self) -> pd.DataFrame:
        """
        Standardized entry point for market analysis.
        Adds 'PredictedOwnership' and 'LeverageScore' columns to the slate.
        """
        df = self.df.copy()
        
        # 1. Calculate Value Metric (Points per $1k)
        # Pros chase high value ratios, especially in the mid-to-low tier.
        df['ValueRatio'] = df['FPPG'] / (df['Salary'] / 1000).replace(0, 1)
        
        # 2. Predicted Ownership Modeling (Market Logic)
        # Baseline ownership
        df['PredictedOwnership'] = 0.08
        
        # 'The Chalk': High value ratio + Stable minutes (proxied by Salary > 4k)
        df.loc[(df['ValueRatio'] > 5.5) & (df['Salary'] >= 4000), 'PredictedOwnership'] += 0.20
        df.loc[(df['ValueRatio'] > 6.5) & (df['Salary'] >= 5000), 'PredictedOwnership'] += 0.15
        
        # 'Elite Stars': High FPPG regardless of value (the 'must-haves')
        df.loc[df['FPPG'] > 40, 'PredictedOwnership'] += 0.10
        
        # 'Value Traps': High value but very cheap (often over-owned 'scrubs')
        df.loc[(df['ValueRatio'] > 5.0) & (df['Salary'] < 4000), 'PredictedOwnership'] += 0.12
        
        # Cap ownership at 65% for reality check
        df['PredictedOwnership'] = df['PredictedOwnership'].clip(upper=0.65)
        
        # 3. Leverage Score Calculation
        # Leverage = Ability to gain ground on the field if the player hits.
        # High FPPG + Low Ownership = High Leverage.
        # We use (1 - Ownership) as a multiplier for the projection.
        df['LeverageScore'] = df['FPPG'] * (1 - df['PredictedOwnership'])
        
        # Normalize LeverageScore to be on a similar scale to AceScore
        # This allows it to influence the optimization without overwhelming it.
        max_fppg = df['FPPG'].max() if not df.empty else 1
        df['LeverageScore'] = (df['LeverageScore'] / max_fppg) * 10 

        return df
    
    def identify_stacks(self) -> Dict[str, List[str]]:
        """Identifies games with high total scores for potential stacking."""
        stacks = {}
        if 'Game' not in self.df.columns:
            return stacks
        
        for game in self.df['Game'].unique():
            game_players = self.df[self.df['Game'] == game]
            # Identify games where both teams have high-scoring players
            if len(game_players) >= 3:
                stacks[str(game)] = game_players['Id'].tolist()
        return stacks

    def get_correlation_boost(self, player_id: str, current_lineup_ids: List[str]) -> float:
        """
        Provides a score boost if a player is in the same game as players 
        already in the lineup (Correlated Game Stacking).
        """
        if 'Game' not in self.df.columns or not current_lineup_ids:
            return 0.0
            
        player_game = self.df.loc[self.df['Id'] == player_id, 'Game'].values
        if len(player_game) == 0:
            return 0.0
            
        lineup_games = self.df[self.df['Id'].isin(current_lineup_ids)]['Game'].tolist()
        
        # Boost for each teammate or opponent in the same game
        match_count = lineup_games.count(player_game[0])
        return 0.5 * match_count