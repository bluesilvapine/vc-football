"""
Core mathematical functions for calculating Elo ratings, expected scores,
margin-of-victory adjustments, and off-season regressions.
"""

from typing import Dict, Tuple
from src.config import (
    INITIAL_ELO,
    HOME_FIELD_ADVANTAGE,
    DEFAULT_K_FACTOR,
    OFFSEASON_REGRESSION_FACTOR,
    PROMOTED_TEAM_ELO
)


def expected_score(
    rating_home: float,
    rating_away: float,
    hfa: float = HOME_FIELD_ADVANTAGE
) -> Tuple[float, float]:
    """
    Calculates the expected score for both the home and away team.
    
    Args:
        rating_home: Current Elo rating of the home team.
        rating_away: Current Elo rating of the away team.
        hfa: Home Field Advantage rating adjustment.
        
    Returns:
        A tuple of floats (expected_home, expected_away).
    """
    # Adjust home rating for home field advantage
    adjusted_home = rating_home + hfa
    
    # Calculate expectation using logistic curve
    exp_home = 1.0 / (1.0 + 10.0 ** ((rating_away - adjusted_home) / 400.0))
    exp_away = 1.0 - exp_home
    
    return exp_home, exp_away


def margin_of_victory_multiplier(goals_home: int, goals_away: int) -> float:
    """
    Calculates the margin of victory (MoV) multiplier to scale Elo updates.
    Based on the historical Nate Silver / FiveThirtyEight soccer Elo formulation.
    
    Args:
        goals_home: Goals scored by the home team.
        goals_away: Goals scored by the away team.
        
    Returns:
        A multiplier (float).
    """
    gd = abs(goals_home - goals_away)
    
    if gd <= 1:
        return 1.0
    elif gd == 2:
        return 1.5
    else:
        return (11.0 + gd) / 8.0


def calculate_update(
    rating_home: float,
    rating_away: float,
    goals_home: int,
    goals_away: int,
    k_factor: float = DEFAULT_K_FACTOR,
    hfa: float = HOME_FIELD_ADVANTAGE,
    use_mov: bool = True
) -> Tuple[float, float]:
    """
    Calculates the Elo rating change for both home and away teams.
    
    Args:
        rating_home: Current Elo of the home team.
        rating_away: Current Elo of the away team.
        goals_home: Goals scored by the home team.
        goals_away: Goals scored by the away team.
        k_factor: Weight constant for the rating update.
        hfa: Home Field Advantage constant.
        use_mov: If True, scales the update using the margin of victory multiplier.
        
    Returns:
        A tuple of floats (home_update, away_update) representing rating change (can be negative).
    """
    # Get expected scores
    exp_home, exp_away = expected_score(rating_home, rating_away, hfa=hfa)
    
    # Determine match outcome (S_H and S_A)
    if goals_home > goals_away:
        score_home, score_away = 1.0, 0.0
    elif goals_home < goals_away:
        score_home, score_away = 0.0, 1.0
    else:
        score_home, score_away = 0.5, 0.5
        
    # Calculate margin of victory multiplier
    multiplier = margin_of_victory_multiplier(goals_home, goals_away) if use_mov else 1.0
    
    # Calculate updates
    update_home = k_factor * multiplier * (score_home - exp_home)
    update_away = k_factor * multiplier * (score_away - exp_away)
    
    return update_home, update_away


def regress_to_mean(
    ratings: Dict[str, float],
    factor: float = OFFSEASON_REGRESSION_FACTOR,
    baseline: float = INITIAL_ELO
) -> Dict[str, float]:
    """
    Regresses a dictionary of team ratings towards the baseline average.
    Typically used during the off-season.
    
    Args:
        ratings: Dict mapping team names to Elo ratings.
        factor: The regression factor (0.0 means no regression, 1.0 means full regression to baseline).
        baseline: The baseline average Elo rating.
        
    Returns:
        A new dict mapping team names to regressed Elo ratings.
    """
    regressed = {}
    for team, rating in ratings.items():
        regressed[team] = rating * (1.0 - factor) + baseline * factor
    return regressed


def transition_seasons(
    previous_ratings: Dict[str, float],
    promoted_teams: list,
    relegated_teams: list,
    regression_factor: float = OFFSEASON_REGRESSION_FACTOR,
    baseline: float = INITIAL_ELO,
    promoted_elo: float = PROMOTED_TEAM_ELO
) -> Dict[str, float]:
    """
    Transitions team ratings from one season to the next by:
    1. Removing relegated teams.
    2. Adding promoted teams with a baseline rating.
    3. Regressing all remaining team ratings towards the baseline.
    
    Args:
        previous_ratings: Final ratings of the previous season.
        promoted_teams: List of newly promoted team names.
        relegated_teams: List of relegated team names.
        regression_factor: Off-season regression weight.
        baseline: Baseline average Elo.
        promoted_elo: Initial rating assigned to promoted teams.
        
    Returns:
        A dictionary of initialized ratings for the new season.
    """
    # Create copy of ratings and remove relegated teams
    new_ratings = {team: rating for team, rating in previous_ratings.items() if team not in relegated_teams}
    
    # Regress remaining teams
    new_ratings = regress_to_mean(new_ratings, factor=regression_factor, baseline=baseline)
    
    # Add promoted teams (un-regressed, they get their specific initial rating)
    for team in promoted_teams:
        new_ratings[team] = promoted_elo
        
    return new_ratings
