"""
Analytical functions to evaluate team volatility, identify upsets,
compare Elo vs. traditional league tables, and compute predictive accuracy metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


def generate_traditional_table(matches_df: pd.DataFrame, season: str) -> pd.DataFrame:
    """
    Generates the final traditional league table (points, goal difference, goals scored) for a season.
    
    Args:
        matches_df: DataFrame containing match details.
        season: The season to calculate for.
        
    Returns:
        A DataFrame representing the league table sorted by points, goal difference, and goals scored.
    """
    df = matches_df[matches_df["Season"] == season].copy()
    
    # Track metrics for each team
    teams = set(df["HomeTeam"].unique()).union(set(df["AwayTeam"].unique()))
    table = {
        team: {"Pld": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "GD": 0, "Pts": 0}
        for team in teams
    }
    
    for idx, row in df.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        hg, ag = row["FTHG"], row["FTAG"]
        result = row["FTR"]
        
        table[home]["Pld"] += 1
        table[away]["Pld"] += 1
        table[home]["GF"] += hg
        table[home]["GA"] += ag
        table[away]["GF"] += ag
        table[away]["GA"] += hg
        
        if result == "H":
            table[home]["W"] += 1
            table[home]["Pts"] += 3
            table[away]["L"] += 1
        elif result == "A":
            table[away]["W"] += 1
            table[away]["Pts"] += 3
            table[home]["L"] += 1
        else:
            table[home]["D"] += 1
            table[home]["Pts"] += 1
            table[away]["D"] += 1
            table[away]["Pts"] += 1
            
    # Calculate goal differences and build DataFrame
    table_records = []
    for team, stats in table.items():
        stats["GD"] = stats["GF"] - stats["GA"]
        stats["Team"] = team
        table_records.append(stats)
        
    table_df = pd.DataFrame(table_records)
    # Sort by Pts desc, GD desc, GF desc
    table_df = table_df.sort_values(by=["Pts", "GD", "GF"], ascending=[False, False, False]).reset_index(drop=True)
    table_df["League_Pos"] = table_df.index + 1
    
    return table_df[["League_Pos", "Team", "Pld", "W", "D", "L", "GF", "GA", "GD", "Pts"]]


def get_end_of_season_rankings(history_df: pd.DataFrame, matches_df: pd.DataFrame, season: str) -> pd.DataFrame:
    """
    Compares the final league table positions with Elo rankings.
    
    Args:
        history_df: Team Elo history DataFrame.
        matches_df: Cleaned matches DataFrame.
        season: The season to compare.
        
    Returns:
        A DataFrame comparing League Position, Elo (Std), and Elo (MoV) rankings.
    """
    # 1. Get traditional table
    trad_table = generate_traditional_table(matches_df, season)
    
    # 2. Get final Elo ratings
    season_history = history_df[history_df["Season"] == season]
    final_date = season_history["Date"].max()
    final_elos = season_history[season_history["Date"] == final_date].copy()
    
    # Standard Elo rankings
    final_elos = final_elos.sort_values(by="Elo_Std", ascending=False).reset_index(drop=True)
    final_elos["Elo_Std_Rank"] = final_elos.index + 1
    
    # MoV Elo rankings
    final_elos = final_elos.sort_values(by="Elo_MoV", ascending=False).reset_index(drop=True)
    final_elos["Elo_MoV_Rank"] = final_elos.index + 1
    
    # Merge datasets
    merged = pd.merge(trad_table, final_elos[["Team", "Elo_Std", "Elo_Std_Rank", "Elo_MoV", "Elo_MoV_Rank"]], on="Team")
    
    # Calculate ranking differences
    merged["Diff_Std"] = merged["League_Pos"] - merged["Elo_Std_Rank"]
    merged["Diff_MoV"] = merged["League_Pos"] - merged["Elo_MoV_Rank"]
    
    return merged[[
        "League_Pos", "Team", "Pts", "Elo_Std", "Elo_Std_Rank", "Diff_Std", "Elo_MoV", "Elo_MoV_Rank", "Diff_MoV"
    ]]


def calculate_team_volatility(history_df: pd.DataFrame, season: str) -> pd.DataFrame:
    """
    Computes Elo rating volatility (std deviation) for every team.
    
    Args:
        history_df: Team Elo history DataFrame.
        season: The season to calculate for.
        
    Returns:
        A DataFrame with teams, their min, max, delta, and standard deviation of ratings.
    """
    df = history_df[history_df["Season"] == season].copy()
    
    vol_records = []
    for team, group in df.groupby("Team"):
        vol_records.append({
            "Team": team,
            "Start_Elo_Std": group.loc[group["Date"].idxmin(), "Elo_Std"],
            "End_Elo_Std": group.loc[group["Date"].idxmax(), "Elo_Std"],
            "Min_Elo_Std": group["Elo_Std"].min(),
            "Max_Elo_Std": group["Elo_Std"].max(),
            "Delta_Elo_Std": group["Elo_Std"].max() - group["Elo_Std"].min(),
            "Vol_Std": group["Elo_Std"].std(),
            
            "Start_Elo_MoV": group.loc[group["Date"].idxmin(), "Elo_MoV"],
            "End_Elo_MoV": group.loc[group["Date"].idxmax(), "Elo_MoV"],
            "Min_Elo_MoV": group["Elo_MoV"].min(),
            "Max_Elo_MoV": group["Elo_MoV"].max(),
            "Delta_Elo_MoV": group["Elo_MoV"].max() - group["Elo_MoV"].min(),
            "Vol_MoV": group["Elo_MoV"].std(),
        })
        
    vol_df = pd.DataFrame(vol_records)
    return vol_df.sort_values(by="Vol_MoV", ascending=False).reset_index(drop=True)


def calculate_outcome_probs(h_elo: float, a_elo: float, hfa: float = 90.0) -> Tuple[float, float, float]:
    """
    Converts Home and Away Elo ratings into distinct probabilities of Home Win, Draw, Away Win.
    Uses standard soccer analytics draw-modelling based on rating differences.
    
    Args:
        h_elo: Home Elo.
        a_elo: Away Elo.
        hfa: Home Field Advantage constant.
        
    Returns:
        A tuple of (Prob_H, Prob_D, Prob_A) that sums to 1.0.
    """
    # 1. Expected points (outcome where win=1, draw=0.5, loss=0)
    adjusted_h = h_elo + hfa
    dr = (a_elo - adjusted_h) / 400.0
    exp_h = 1.0 / (1.0 + 10.0 ** dr)
    exp_a = 1.0 - exp_h
    
    # 2. Draw probability modeled as a Gaussian function of rating difference
    # Draw prob peaks at ~0.26 when rating difference is 0, and decays for larger gaps
    prob_d = 0.26 * np.exp(-0.5 * (dr * 400.0 / 300.0) ** 2)
    
    # 3. Derive win probabilities from expectation and draw probability
    # Since exp_h = prob_h + 0.5 * prob_d -> prob_h = exp_h - 0.5 * prob_d
    prob_h = max(0.0, exp_h - 0.5 * prob_d)
    prob_a = max(0.0, exp_a - 0.5 * prob_d)
    
    # Normalize to ensure they sum to exactly 1.0
    total = prob_h + prob_d + prob_a
    return prob_h / total, prob_d / total, prob_a / total


def get_largest_upsets(matches_df: pd.DataFrame, season: str, n: int = 5) -> pd.DataFrame:
    """
    Identifies the matches with the most unexpected outcomes.
    Unexpected is defined by the probability of the winning (or drawing) team under the MoV Elo model.
    
    Args:
        matches_df: Matches DataFrame containing before/after ratings.
        season: The season to search.
        n: Number of upsets to return.
        
    Returns:
        A DataFrame of the top N upsets.
    """
    df = matches_df[matches_df["Season"] == season].copy()
    
    upset_records = []
    for idx, row in df.iterrows():
        h_elo = row["Home_Elo_Before_MoV"]
        a_elo = row["Away_Elo_Before_MoV"]
        result = row["FTR"]
        
        prob_h, prob_d, prob_a = calculate_outcome_probs(h_elo, a_elo)
        
        # Outcome probability represents probability of the ACTUAL result
        if result == "H":
            outcome_prob = prob_h
            expected_winner = "Home" if h_elo + 90 >= a_elo else "Away"
        elif result == "A":
            outcome_prob = prob_a
            expected_winner = "Away" if a_elo > h_elo + 90 else "Home"
        else:
            outcome_prob = prob_d
            expected_winner = "Home" if h_elo + 90 > a_elo + 100 else "Away" # Draw is not expected if gap is massive
            
        upset_records.append({
            "Date": row["Date"],
            "Match": f"{row['HomeTeam']} {row['FTHG']}-{row['FTAG']} {row['AwayTeam']}",
            "Home_Elo": h_elo,
            "Away_Elo": a_elo,
            "Result": result,
            "Prob_Home_Win": prob_h,
            "Prob_Draw": prob_d,
            "Prob_Away_Win": prob_a,
            "Actual_Outcome_Prob": outcome_prob,
        })
        
    upset_df = pd.DataFrame(upset_records)
    # Upsets are outcomes with lowest actual outcome probability
    return upset_df.sort_values(by="Actual_Outcome_Prob").head(n).reset_index(drop=True)


def calculate_prediction_metrics(matches_df: pd.DataFrame, season: str) -> Dict[str, float]:
    """
    Evaluates predictive accuracy of the Standard and MoV Elo models.
    Computes Log Loss, Brier Score, and Accuracy (predicting the highest probability class).
    
    Args:
        matches_df: Matches DataFrame.
        season: Season to evaluate.
        
    Returns:
        A dictionary containing evaluation metrics for both models.
    """
    df = matches_df[matches_df["Season"] == season].copy()
    
    metrics = {}
    
    for suffix in ["Std", "MoV"]:
        brier_sum = 0.0
        log_loss_sum = 0.0
        correct_preds = 0
        
        for idx, row in df.iterrows():
            h_elo = row[f"Home_Elo_Before_{suffix}"]
            a_elo = row[f"Away_Elo_Before_{suffix}"]
            result = row["FTR"]
            
            prob_h, prob_d, prob_a = calculate_outcome_probs(h_elo, a_elo)
            
            # True values (one-hot encoded)
            y_h = 1.0 if result == "H" else 0.0
            y_d = 1.0 if result == "D" else 0.0
            y_a = 1.0 if result == "A" else 0.0
            
            # 1. Brier Score component: sum((p_j - y_j)^2)
            brier_sum += (prob_h - y_h) ** 2 + (prob_d - y_d) ** 2 + (prob_a - y_a) ** 2
            
            # 2. Log Loss component: -log(p_actual)
            p_actual = prob_h if result == "H" else (prob_d if result == "D" else prob_a)
            # Clip probability to avoid log(0)
            p_actual = np.clip(p_actual, 1e-15, 1.0 - 1e-15)
            log_loss_sum += -np.log(p_actual)
            
            # 3. Accuracy: predict class with max probability
            probs = [prob_h, prob_d, prob_a]
            max_idx = np.argmax(probs)
            pred_result = ["H", "D", "A"][max_idx]
            if pred_result == result:
                correct_preds += 1
                
        n_matches = len(df)
        metrics[f"Brier_{suffix}"] = brier_sum / n_matches
        metrics[f"LogLoss_{suffix}"] = log_loss_sum / n_matches
        metrics[f"Accuracy_{suffix}"] = correct_preds / n_matches
        
    return metrics
