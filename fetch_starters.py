import os
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime

# =========================================================
# CONFIG
# =========================================================
FILE_PATH = "data.csv"
OUTPUT_FILE = "starter_context.csv"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# =========================================================
# SCRAPER ENGINE
# =========================================================

def get_rotowire_starters():
    """
    Scrapes Rotowire's NBA lineups page. 
    Returns a dictionary of {player_name: status_string}
    """
    url = "https://www.rotowire.com/basketball/nba-lineups.php"
    headers = {"User-Agent": USER_AGENT}
    starter_map = {}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code != 200:
            print(f"[ERROR] Rotowire returned status {response.status_code}")
            return starter_map

        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Rotowire organizes players into 'lineup__list' for each game
        lineup_boxes = soup.find_all('ul', class_='lineup__list')
        
        for box in lineup_boxes:
            players = box.find_all('li', class_='lineup__player')
            for p in players:
                # Check for the expected starter icon or class
                name_elem = p.find('a')
                if name_elem:
                    name = name_elem.text.strip()
                    # If they are in this list, they are at least projected
                    starter_map[name] = "Projected"
                    
                    # Rotowire often marks confirmed starters with a checkmark or specific class
                    if p.find('span', class_='check'):
                        starter_map[name] = "Confirmed"

        return starter_map
    except Exception as e:
        print(f"[ERROR] Rotowire scrape failed: {e}")
        return starter_map

def get_injury_report():
    """
    Pulls basic injury data. In a real Ace-level setup, 
    this would hit a direct JSON feed, but we will use Rotowire injuries for stability.
    """
    url = "https://www.rotowire.com/basketball/injuries.php"
    headers = {"User-Agent": USER_AGENT}
    injury_map = {}

    try:
        response = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(response.text, 'html.parser')
        rows = soup.find_all('tr', class_='is-injury')
        
        for row in rows:
            name_col = row.find('td', class_='is-player')
            status_col = row.find('td', class_='is-status')
            if name_col and status_col:
                name = name_col.text.strip()
                status = status_col.text.strip() # GTD, Out, etc.
                injury_map[name] = status
        return injury_map
    except:
        return injury_map

# =========================================================
# PROCESSING
# =========================================================

def main():
    print("🚀 Starting Starter/Injury Refresh...")
    
    # 1. Load player pool
    if not os.path.exists(FILE_PATH):
        print(f"[CRITICAL] {FILE_PATH} not found. Scraper cannot map players.")
        return
    
    df = pd.read_csv(FILE_PATH)
    # Handle both Name and Nickname columns
    name_col = 'Nickname' if 'Nickname' in df.columns else 'Name'
    
    # 2. Run Scrapers
    starters = get_rotowire_starters()
    injuries = get_injury_report()
    
    print(f"Scraped {len(starters)} starter entries and {len(injuries)} injury entries.")

    # 3. Build Context File
    context_rows = []
    for _, row in df.iterrows():
        name = row[name_col]
        
        # Logic for flags
        status = injuries.get(name, "Healthy")
        starter_status = starters.get(name, "Bench")
        
        is_starter = 1 if starter_status in ["Projected", "Confirmed"] else 0
        is_confirmed = 1 if starter_status == "Confirmed" else 0
        is_out = 1 if status.lower() in ["out", "o"] else 0
        is_q = 1 if "q" in status.lower() or "gtd" in status.lower() else 0

        context_rows.append({
            "Name": name,
            "Team": row.get('Team', 'UNK'),
            "StarterFlag": is_starter,
            "ConfirmedStarterFlag": is_confirmed,
            "Status": status,
            "OutFlag": is_out,
            "QuestionableFlag": is_q,
            "MinutesTrustTier": "high" if is_confirmed else ("med" if is_starter else "low")
        })

    context_df = pd.DataFrame(context_rows)
    context_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"✅ Context File Built: {OUTPUT_FILE}")
    print(f"Starters Found: {context_df['StarterFlag'].sum()} | Out: {context_df['OutFlag'].sum()}")

if __name__ == "__main__":
    main()