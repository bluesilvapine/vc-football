"""
Functions to download, cache, and clean Premier League match results from football-data.co.uk.
"""

import os
import pandas as pd
import requests
from src.config import DATA_URLS


def download_season_data(season_name: str, target_dir: str = "data/raw") -> str:
    """
    Downloads raw match results for a given season and saves it as a CSV file locally.
    
    Args:
        season_name: The season name, e.g., "2024-25" or "2025-26".
        target_dir: Directory where raw CSV files are saved.
        
    Returns:
        The file path to the saved CSV.
    """
    if season_name not in DATA_URLS:
        raise ValueError(f"Season '{season_name}' is not defined in config.DATA_URLS")
        
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, f"{season_name}.csv")
    
    # Download the CSV file if it doesn't exist
    if not os.path.exists(target_path):
        url = DATA_URLS[season_name]
        print(f"Downloading {season_name} data from {url}...")
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        
        with open(target_path, "wb") as f:
            f.write(response.content)
        print(f"Saved to {target_path}")
    else:
        print(f"Using cached file: {target_path}")
        
    return target_path


def load_and_clean_matches(file_path: str) -> pd.DataFrame:
    """
    Loads match CSV data, cleans types, parses dates, and sorts them chronologically.
    
    Args:
        file_path: Path to the raw CSV file.
        
    Returns:
        A cleaned and sorted pandas DataFrame.
    """
    # Load only the columns we need to prevent memory issues and handle extraneous data
    required_cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    
    # Read CSV, parse Date column, handling potential trailing rows
    df = pd.read_csv(file_path)
    
    # Drop rows that are entirely empty (common in football-data.co.uk csv feeds)
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    
    # Retain required columns and check if they exist
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"CSV is missing required columns: {missing_cols}")
        
    df = df[required_cols].copy()
    
    # Parse dates: dayfirst=True is critical for football-data.co.uk format
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    
    # Clean string columns
    df["HomeTeam"] = df["HomeTeam"].str.strip()
    df["AwayTeam"] = df["AwayTeam"].str.strip()
    
    # Convert goals to integers
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    
    # Sort chronologically by Date
    df = df.sort_values(by="Date").reset_index(drop=True)
    
    return df
