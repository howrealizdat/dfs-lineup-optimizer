"""
Output Formatter — FanDuel NBA Classic 9-slot upload
Slot order matches FanDuel display: PG, PG, SG, SG, SF, SF, PF, PF, C
"""

import pandas as pd
from typing import List

SLOT_ORDER = ["PG", "PG", "SG", "SG", "SF", "SF", "PF", "PF", "C"]


class OutputFormatter:

    def __init__(self):
        self.fd_columns = SLOT_ORDER  # 9 columns matching FanDuel display order

    def format_for_fanduel_upload(self, lineups: List[pd.DataFrame]) -> pd.DataFrame:
        upload_rows = []
        seen        = set()

        for idx, lp in enumerate(lineups):
            row = self._build_row(lp, idx + 1)
            if row is None:
                continue

            # Duplicate lineup check
            fingerprint = tuple(row)
            if fingerprint in seen:
                print(f"  [WARN] Lineup {idx+1} is a duplicate. Skipping.")
                continue

            # Duplicate player within lineup check
            if len(set(row)) < len(row):
                dupes = [pid for pid in row if row.count(pid) > 1]
                print(f"  [ERROR] Lineup {idx+1} has duplicate player IDs: {dupes}. Skipping.")
                continue

            seen.add(fingerprint)
            upload_rows.append(row)

        # Build DataFrame with 9 columns in FanDuel slot order
        # Note: pandas allows duplicate column names which is fine for CSV writing
        result = pd.DataFrame(upload_rows, columns=self.fd_columns)
        return result

    def _build_row(self, lp: pd.DataFrame, lineup_num: int):
        """
        Returns a list of 9 player IDs in SLOT_ORDER sequence.
        Uses the solver's slot assignment stored in _assigned_slot_idx.
        """
        if "_assigned_slot_idx" not in lp.columns:
            print(f"  [ERROR] Lineup {lineup_num}: missing slot assignment data.")
            return None

        # Build slot_idx -> player_id mapping
        slot_to_player = {}
        for _, player_row in lp.iterrows():
            slot_idx = player_row["_assigned_slot_idx"]
            if pd.notna(slot_idx):
                slot_to_player[int(slot_idx)] = player_row["Id"]

        # Output player IDs in slot index order (0-8 = PG,PG,SG,SG,SF,SF,PF,PF,C)
        row = []
        for slot_idx in range(len(SLOT_ORDER)):
            pid = slot_to_player.get(slot_idx)
            if pid is None:
                print(f"  [ERROR] Lineup {lineup_num}: no player assigned to slot {slot_idx} "
                      f"({SLOT_ORDER[slot_idx]}). Skipping.")
                return None
            row.append(pid)

        return row

    def calculate_exposures(self, lineups: List[pd.DataFrame]) -> pd.DataFrame:
        counts = {}
        total  = len(lineups)
        if total == 0:
            return pd.DataFrame()

        for lp in lineups:
            for _, row in lp.iterrows():
                name         = row["Name"]
                counts[name] = counts.get(name, 0) + 1

        data = [{"Name": name, "Exposure %": round((cnt / total) * 100, 1)}
                for name, cnt in counts.items()]

        result      = pd.DataFrame(data).sort_values("Exposure %", ascending=False)
        all_players = pd.concat(lineups)[["Name", "Position"]].drop_duplicates("Name")
        result      = result.merge(all_players, on="Name", how="left")

        return result[["Name", "Position", "Exposure %"]].reset_index(drop=True)
