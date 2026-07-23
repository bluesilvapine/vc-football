"""
Simulation engine that runs Elo models across multiple Premier League seasons
and generates historic Elo trajectories for analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from src.config import INITIAL_ELO, PROMOTED_TEAM_ELO, OFFSEASON_REGRESSION_FACTOR
from src.elo import calculate_update, transition_seasons


def run_multi_season_elo(
    seasons_data: Dict[str, pd.DataFrame],
    k_factor: float = 20.0,
    hfa: float = 90.0,
    regression_factor: float = OFFSEASON_REGRESSION_FACTOR
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs Elo simulation sequentially across multiple seasons.
    Automatically infers promotions/relegations between seasons.
    
    Args:
        seasons_data: Dict mapping season name (e.g. "2024-25") to its cleaned match DataFrame.
        k_factor: Default K-factor for Elo.
        hfa: Home Field Advantage constant.
        regression_factor: Off-season regression weight.
        
    Returns:
        A tuple of two DataFrames:
        1. matches_df: All matches with before/after Elo ratings for Standard and MoV models.
        2. history_df: Cumulative historical ratings for every team after each match.
    """
    # Sort seasons key chronologically
    sorted_seasons = sorted(seasons_data.keys())
    
    # Track current Elo ratings for each team
    # Dicts: team_name -> current_elo
    current_ratings_std = {}
    current_ratings_mov = {}
    
    # Store records for match output and team histories
    match_records = []
    history_records = []
    
    # Helper to record initial state (date = start of season)
    def record_history(date, team, elo_std, elo_mov, season):
        history_records.append({
            "Season": season,
            "Date": date,
            "Team": team,
            "Elo_Std": elo_std,
            "Elo_MoV": elo_mov
        })

    for i, season in enumerate(sorted_seasons):
        df = seasons_data[season].copy()
        unique_teams = set(df["HomeTeam"].unique()).union(set(df["AwayTeam"].unique()))
        
        # Initialize ratings for the first season
        if i == 0:
            for team in unique_teams:
                current_ratings_std[team] = INITIAL_ELO
                current_ratings_mov[team] = INITIAL_ELO
                
                # Record initial 1500 state at a date slightly before the first match
                min_date = df["Date"].min() - pd.Timedelta(days=1)
                record_history(min_date, team, INITIAL_ELO, INITIAL_ELO, season)
        else:
            # Transition from previous season
            prev_season = sorted_seasons[i - 1]
            prev_df = seasons_data[prev_season]
            prev_teams = set(prev_df["HomeTeam"].unique()).union(set(prev_df["AwayTeam"].unique()))
            
            # Infer relegated and promoted teams
            relegated = list(prev_teams - unique_teams)
            promoted = list(unique_teams - prev_teams)
            
            print(f"Transitioning {prev_season} -> {season}")
            print(f"  Relegated: {relegated}")
            print(f"  Promoted: {promoted}")
            
            # Apply off-season transition
            current_ratings_std = transition_seasons(
                current_ratings_std,
                promoted_teams=promoted,
                relegated_teams=relegated,
                regression_factor=regression_factor,
                baseline=INITIAL_ELO,
                promoted_elo=PROMOTED_TEAM_ELO
            )
            current_ratings_mov = transition_seasons(
                current_ratings_mov,
                promoted_teams=promoted,
                relegated_teams=relegated,
                regression_factor=regression_factor,
                baseline=INITIAL_ELO,
                promoted_elo=PROMOTED_TEAM_ELO
            )
            
            # Record post-transition initial states
            min_date = df["Date"].min() - pd.Timedelta(days=1)
            for team in unique_teams:
                record_history(min_date, team, current_ratings_std[team], current_ratings_mov[team], season)
        
        # Process matches chronologically
        for idx, row in df.iterrows():
            date = row["Date"]
            home = row["HomeTeam"]
            away = row["AwayTeam"]
            hg = row["FTHG"]
            ag = row["FTAG"]
            
            # Get before Elo ratings
            h_std_before = current_ratings_std[home]
            a_std_before = current_ratings_std[away]
            
            h_mov_before = current_ratings_mov[home]
            a_mov_before = current_ratings_mov[away]
            
            # Calculate Standard Elo updates (use_mov = False)
            up_h_std, up_a_std = calculate_update(
                h_std_before, a_std_before, hg, ag,
                k_factor=k_factor, hfa=hfa, use_mov=False
            )
            
            # Calculate MoV Elo updates (use_mov = True)
            up_h_mov, up_a_mov = calculate_update(
                h_mov_before, a_mov_before, hg, ag,
                k_factor=k_factor, hfa=hfa, use_mov=True
            )
            
            # Apply updates
            h_std_after = h_std_before + up_h_std
            a_std_after = a_std_before + up_a_std
            current_ratings_std[home] = h_std_after
            current_ratings_std[away] = a_std_after
            
            h_mov_after = h_mov_before + up_h_mov
            a_mov_after = a_mov_before + up_a_mov
            current_ratings_mov[home] = h_mov_after
            current_ratings_mov[away] = a_mov_after
            
            # Save match record
            match_records.append({
                "Season": season,
                "Date": date,
                "HomeTeam": home,
                "AwayTeam": away,
                "FTHG": hg,
                "FTAG": ag,
                "FTR": row["FTR"],
                "Home_Elo_Before_Std": h_std_before,
                "Away_Elo_Before_Std": a_std_before,
                "Home_Elo_After_Std": h_std_after,
                "Away_Elo_After_Std": a_std_after,
                "Home_Elo_Before_MoV": h_mov_before,
                "Away_Elo_Before_MoV": a_mov_before,
                "Home_Elo_After_MoV": h_mov_after,
                "Away_Elo_After_MoV": a_mov_after,
            })
            
            # Save history records
            record_history(date, home, h_std_after, h_mov_after, season)
            record_history(date, away, a_std_after, a_mov_after, season)

    # Convert to DataFrames
    matches_df = pd.DataFrame(match_records)
    history_df = pd.DataFrame(history_records)
    
    # Sort history records
    history_df = history_df.sort_values(by=["Season", "Team", "Date"]).reset_index(drop=True)
    
    return matches_df, history_df
