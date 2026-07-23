"""
Visualization module to generate publication-quality figures:
- Elo progression charts over time.
- Slope graphs comparing league standings vs. Elo rank.
- Net Elo change bar charts.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List

# Setup visual defaults for premium style
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300


def plot_elo_progression(
    history_df: pd.DataFrame,
    season: str,
    output_dir: str = "results/figures",
    highlight_teams: List[str] = None
) -> str:
    """
    Plots the Elo rating progression over time for all clubs.
    Highlights specific teams for clarity.
    
    Args:
        history_df: History DataFrame containing Elo ratings over time.
        season: The season to plot.
        output_dir: Folder to save the figure.
        highlight_teams: List of team names to colorize. Other teams will be in gray.
        
    Returns:
        The file path of the saved figure.
    """
    df = history_df[history_df["Season"] == season].copy()
    
    # Ensure folder exists
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "elo_progression.png")
    
    # Determine highlight teams if none provided (e.g., top 4 and bottom 3 by final rating)
    if highlight_teams is None:
        final_date = df["Date"].max()
        final_ratings = df[df["Date"] == final_date].sort_values(by="Elo_MoV", ascending=False)
        top_teams = final_ratings["Team"].head(4).tolist()
        bottom_teams = final_ratings["Team"].tail(3).tolist()
        highlight_teams = top_teams + bottom_teams
        
    # Styling variables
    sns.set_theme(style="whitegrid", rc={"grid.color": "#f1f1f1", "axes.edgecolor": "#cccccc"})
    fig, ax = plt.subplots(figsize=(12, 7.5))
    
    # Color palette for highlighted teams
    colors = sns.color_palette("husl", len(highlight_teams))
    team_colors = dict(zip(highlight_teams, colors))
    
    # Plot each team
    for team, group in df.groupby("Team"):
        group = group.sort_values(by="Date")
        if team in highlight_teams:
            ax.plot(
                group["Date"], group["Elo_MoV"], 
                label=team, color=team_colors[team], linewidth=2.5, zorder=3
            )
            # Add final rating label next to the line
            final_row = group.iloc[-1]
            ax.text(
                final_row["Date"] + pd.Timedelta(days=2), final_row["Elo_MoV"],
                f" {team} ({int(final_row['Elo_MoV'])})",
                color=team_colors[team], va="center", fontsize=8, weight="bold"
            )
        else:
            ax.plot(
                group["Date"], group["Elo_MoV"], 
                color="#dddddd", alpha=0.6, linewidth=1.2, zorder=2
            )
            
    # Title & Labels
    ax.set_title(
        f"Premier League Elo Rating Evolution ({season})\n"
        f"Goal-Difference Adjusted Elo (Highlighted: Top 4 & Relegation Contenders)",
        fontsize=14, weight="bold", pad=20, color="#2c3e50"
    )
    ax.set_xlabel("Date", fontsize=11, labelpad=10, color="#555555")
    ax.set_ylabel("Elo Rating (MoV Model)", fontsize=11, labelpad=10, color="#555555")
    
    # Customize axes
    ax.tick_params(colors="#555555", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    
    # Add buffer on x axis for labels
    max_date = df["Date"].max()
    ax.set_xlim(df["Date"].min(), max_date + pd.Timedelta(days=55))
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    
    return output_path


def plot_elo_vs_table(
    comparison_df: pd.DataFrame,
    season: str,
    output_dir: str = "results/figures"
) -> str:
    """
    Creates a slopegraph comparing traditional league positions vs. Elo rankings.
    
    Args:
        comparison_df: DataFrame output by get_end_of_season_rankings.
        season: The season to plot.
        output_dir: Folder to save the figure.
        
    Returns:
        The file path of the saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "elo_vs_table_rank.png")
    
    df = comparison_df.copy()
    
    fig, ax = plt.subplots(figsize=(8, 10))
    
    # Sort by League Pos ascending (1 to 20)
    df = df.sort_values(by="League_Pos")
    
    # Colors
    c_over = "#2ecc71" # Overperforming expectation (higher Elo rank than table rank)
    c_under = "#e74c3c" # Underperforming expectation
    c_neutral = "#7f8c8d" # Same or close
    
    for idx, row in df.iterrows():
        l_pos = row["League_Pos"]
        e_pos = row["Elo_MoV_Rank"]
        diff = row["Diff_MoV"] # League_Pos - Elo_MoV_Rank. If positive, Elo rank is better than table pos (e.g. 5th pos, 3rd elo -> diff=2, meaning overperforming).
        
        if diff > 1:
            color = c_over
            style = "solid"
            weight = "bold"
        elif diff < -1:
            color = c_under
            style = "solid"
            weight = "bold"
        else:
            color = c_neutral
            style = "dashed"
            weight = "normal"
            
        # Draw slope lines
        ax.plot([1, 2], [21 - l_pos, 21 - e_pos], color=color, linestyle=style, alpha=0.8, linewidth=1.5)
        
        # Add labels
        ax.text(
            0.95, 21 - l_pos, f"{row['Team']} ({int(row['Pts'])} pts)", 
            color="#333333", ha="right", va="center", fontsize=9, weight=weight
        )
        ax.text(
            2.05, 21 - e_pos, f"{row['Team']} (Elo: {int(row['Elo_MoV'])})", 
            color="#333333", ha="left", va="center", fontsize=9, weight=weight
        )
        
    # Set axis limits & formatting
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(0, 22)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["League Table Position", "Elo Strength Ranking"], fontsize=12, weight="bold", color="#2c3e50")
    
    # Hide everything else
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    ax.get_yaxis().set_visible(False)
    
    # Title
    ax.set_title(
        f"Traditional Table Rank vs. Elo Rating Rank ({season})\n"
        f"Green = Elo values team higher | Red = Elo values team lower",
        fontsize=13, weight="bold", pad=20, color="#2c3e50"
    )
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    
    return output_path


def plot_elo_changes(
    volatility_df: pd.DataFrame,
    season: str,
    output_dir: str = "results/figures"
) -> str:
    """
    Creates a horizontal bar chart showing the net Elo change for each team across the season.
    
    Args:
        volatility_df: Volatility DataFrame output by calculate_team_volatility.
        season: The season to plot.
        output_dir: Folder to save the figure.
        
    Returns:
        The file path of the saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "elo_net_change.png")
    
    # Calculate net change: End_Elo_MoV - Start_Elo_MoV
    df = volatility_df.copy()
    df["Net_Change"] = df["End_Elo_MoV"] - df["Start_Elo_MoV"]
    df = df.sort_values(by="Net_Change", ascending=True)
    
    # Choose red/green colors
    colors = ["#2ecc71" if x >= 0 else "#e74c3c" for x in df["Net_Change"]]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(df["Team"], df["Net_Change"], color=colors, height=0.6, edgecolor="#555555", linewidth=0.5)
    
    # Add values on the bars
    for bar in bars:
        width = bar.get_width()
        if width >= 0:
            ax.text(
                width + 2, bar.get_y() + bar.get_height()/2, 
                f"+{int(width)}", 
                va="center", ha="left", fontsize=9, color="#27ae60", weight="bold"
            )
        else:
            ax.text(
                width - 2, bar.get_y() + bar.get_height()/2, 
                f"{int(width)}", 
                va="center", ha="right", fontsize=9, color="#c0392b", weight="bold"
            )
            
    # Labels and titles
    ax.set_title(
        f"Net Elo Rating Change across the {season} Season\n"
        f"Calculated using Goal-Difference Adjusted Elo (MoV Model)",
        fontsize=14, weight="bold", pad=20, color="#2c3e50"
    )
    ax.set_xlabel("Net Elo Change", fontsize=11, labelpad=10, color="#555555")
    
    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.spines["left"].set_color("#cccccc")
    
    # Add grid
    ax.xaxis.grid(True, linestyle="--", alpha=0.5, color="#e0e0e0")
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    
    return output_path
