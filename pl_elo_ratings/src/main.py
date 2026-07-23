"""
Main execution script to run the end-to-end pipeline:
1. Downloads 2024-25 and 2025-26 Premier League data.
2. Cleans and processes the data.
3. Runs the multi-season Elo simulation (Standard vs MoV).
4. Conducts analytics (rankings, volatility, upsets, predictions).
5. Generates high-quality visualizations.
"""

import os
import pandas as pd
from src.data_loader import download_season_data, load_and_clean_matches
from src.simulation import run_multi_season_elo
from src.analysis import (
    get_end_of_season_rankings,
    calculate_team_volatility,
    get_largest_upsets,
    calculate_prediction_metrics
)
from src.visualization import (
    plot_elo_progression,
    plot_elo_vs_table,
    plot_elo_changes
)


def main():
    print("=" * 60)
    print("PL Team Strength Evolution using Elo Ratings (2025–26)")
    print("=" * 60)
    
    # 1. Download data
    print("\n[Step 1] Loading Season Data...")
    try:
        path_2425 = download_season_data("2024-25")
        path_2526 = download_season_data("2025-26")
    except Exception as e:
        print(f"Error downloading data: {e}")
        return
        
    # 2. Clean and load matches
    print("\n[Step 2] Cleaning and Sorting Match Logs...")
    df_2425 = load_and_clean_matches(path_2425)
    df_2526 = load_and_clean_matches(path_2526)
    
    print(f"  Loaded 2024-25 season: {len(df_2425)} matches.")
    print(f"  Loaded 2025-26 season: {len(df_2526)} matches.")
    
    seasons_data = {
        "2024-25": df_2425,
        "2025-26": df_2526
    }
    
    # 3. Run Elo simulation
    print("\n[Step 3] Running Sequential Elo Calculations...")
    matches_df, history_df = run_multi_season_elo(seasons_data)
    
    # Save processed files
    os.makedirs("data/processed", exist_ok=True)
    matches_df.to_csv("data/processed/matches_with_elo.csv", index=False)
    history_df.to_csv("data/processed/team_ratings_history.csv", index=False)
    print("  Saved processed files in data/processed/")
    
    # 4. Perform Analysis for the 2025-26 season
    print("\n[Step 4] Running Analysis for the 2025–26 Season...")
    os.makedirs("results/reports", exist_ok=True)
    
    # A. End of season rankings comparison
    comp_df = get_end_of_season_rankings(history_df, matches_df, "2025-26")
    comp_df.to_csv("results/reports/table_comparison_2025-26.csv", index=False)
    print("  Created final rankings comparison table.")
    
    # B. Elo rating volatility
    vol_df = calculate_team_volatility(history_df, "2025-26")
    vol_df.to_csv("results/reports/volatility_2025-26.csv", index=False)
    print("  Created team volatility table.")
    
    # C. Largest upsets
    upsets_df = get_largest_upsets(matches_df, "2025-26", n=5)
    upsets_df.to_csv("results/reports/upsets_2025-26.csv", index=False)
    print("  Identified top 5 largest upsets.")
    
    # D. Predictive performance
    metrics = calculate_prediction_metrics(matches_df, "2025-26")
    
    # Write a small summary report to a text file
    report_path = "results/reports/summary_report_2025-26.txt"
    with open(report_path, "w") as f:
        f.write("PL ELO RATINGS 2025-26 SUMMARY REPORT\n")
        f.write("=" * 40 + "\n\n")
        f.write("Predictive Performance Metrics:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Standard Elo Model:\n")
        f.write(f"  Log Loss:      {metrics['LogLoss_Std']:.4f}\n")
        f.write(f"  Brier Score:   {metrics['Brier_Std']:.4f}\n")
        f.write(f"  Accuracy:      {metrics['Accuracy_Std'] * 100:.2f}%\n\n")
        f.write(f"MoV (Goal Difference Adjusted) Elo Model:\n")
        f.write(f"  Log Loss:      {metrics['LogLoss_MoV']:.4f}\n")
        f.write(f"  Brier Score:   {metrics['Brier_MoV']:.4f}\n")
        f.write(f"  Accuracy:      {metrics['Accuracy_MoV'] * 100:.2f}%\n")
    print(f"  Saved summary reports to {report_path}")
    
    # 5. Generate Visualizations
    print("\n[Step 5] Generating Publication-Quality Figures...")
    os.makedirs("results/figures", exist_ok=True)
    
    path_prog = plot_elo_progression(history_df, "2025-26")
    print(f"  Generated Elo progression chart: {path_prog}")
    
    path_vs = plot_elo_vs_table(comp_df, "2025-26")
    print(f"  Generated League vs Elo Rank slope graph: {path_vs}")
    
    path_changes = plot_elo_changes(vol_df, "2025-26")
    print(f"  Generated Net Elo change bar chart: {path_changes}")
    
    print("\nPipeline run complete! Review reports in results/reports/ and figures in results/figures/.")


if __name__ == "__main__":
    main()
