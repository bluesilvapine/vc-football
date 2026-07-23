import pytest
from src.elo import (
    expected_score,
    margin_of_victory_multiplier,
    calculate_update,
    regress_to_mean,
    transition_seasons
)
from src.config import INITIAL_ELO, PROMOTED_TEAM_ELO


def test_expected_score_no_hfa():
    # If no home field advantage, equal teams should have 0.5 expected score
    exp_h, exp_a = expected_score(1500, 1500, hfa=0)
    assert pytest.approx(exp_h, 0.001) == 0.5
    assert pytest.approx(exp_a, 0.001) == 0.5


def test_expected_score_with_hfa():
    # Home team has rating 1500, away has 1500. With HFA=100, Home adjusted is 1600.
    # expectation: 1 / (1 + 10^((1500-1600)/400)) = 1 / (1 + 10^(-0.25)) = 1 / (1 + 0.5623) = 0.64
    exp_h, exp_a = expected_score(1500, 1500, hfa=100)
    assert exp_h > 0.60
    assert exp_h < 0.68
    assert pytest.approx(exp_h + exp_a, 0.001) == 1.0


def test_margin_of_victory_multiplier():
    # GD <= 1: multiplier should be 1.0
    assert margin_of_victory_multiplier(1, 0) == 1.0
    assert margin_of_victory_multiplier(1, 1) == 1.0
    assert margin_of_victory_multiplier(0, 0) == 1.0
    
    # GD == 2: multiplier should be 1.5
    assert margin_of_victory_multiplier(3, 1) == 1.5
    assert margin_of_victory_multiplier(0, 2) == 1.5
    
    # GD >= 3: multiplier should be (11 + GD) / 8
    # GD = 3 -> (11 + 3) / 8 = 14 / 8 = 1.75
    assert margin_of_victory_multiplier(4, 1) == 1.75
    # GD = 4 -> (11 + 4) / 8 = 15 / 8 = 1.875
    assert margin_of_victory_multiplier(0, 4) == 1.875


def test_calculate_update_zero_sum():
    # Elo changes should be symmetric/zero-sum (update_home + update_away == 0)
    up_h, up_a = calculate_update(1600, 1400, goals_home=2, goals_away=1, k_factor=20, hfa=80)
    assert pytest.approx(up_h + up_a, 0.001) == 0.0


def test_calculate_update_draw_effect():
    # If equal ratings (1500) and HFA=100, Home has adjusted 1600.
    # A draw (1-1) is a underperformance for home, so home should lose rating, away should gain.
    up_h, up_a = calculate_update(1500, 1500, goals_home=1, goals_away=1, k_factor=20, hfa=100)
    assert up_h < 0
    assert up_a > 0
    assert pytest.approx(up_h + up_a, 0.001) == 0.0


def test_regress_to_mean():
    ratings = {"Team A": 1600.0, "Team B": 1350.0, "Team C": 1500.0}
    # Regress with factor 0.20
    # Team A: 1600 * 0.8 + 1500 * 0.2 = 1280 + 300 = 1580
    # Team B: 1350 * 0.8 + 1500 * 0.2 = 1080 + 300 = 1380
    # Team C: 1500 * 0.8 + 1500 * 0.2 = 1200 + 300 = 1500
    regressed = regress_to_mean(ratings, factor=0.20, baseline=1500.0)
    assert regressed["Team A"] == 1580.0
    assert regressed["Team B"] == 1380.0
    assert regressed["Team C"] == 1500.0


def test_transition_seasons():
    ratings = {
        "Man City": 1700.0,
        "Arsenal": 1650.0,
        "Luton": 1380.0,
        "Burnley": 1350.0,
        "Sheffield Utd": 1300.0
    }
    promoted = ["Leicester", "Ipswich", "Southampton"]
    relegated = ["Luton", "Burnley", "Sheffield Utd"]
    
    new_ratings = transition_seasons(
        ratings,
        promoted_teams=promoted,
        relegated_teams=relegated,
        regression_factor=0.33,
        baseline=INITIAL_ELO,
        promoted_elo=PROMOTED_TEAM_ELO
    )
    
    # Relegated teams should be removed
    for team in relegated:
        assert team not in new_ratings
        
    # Promoted teams should be added at promoted_elo
    for team in promoted:
        assert new_ratings[team] == PROMOTED_TEAM_ELO
        
    # Remaining teams should be regressed
    # Man City: 1700 * (1 - 0.33) + 1500 * 0.33 = 1700 * 0.67 + 495 = 1139 + 495 = 1634
    assert pytest.approx(new_ratings["Man City"], 0.01) == 1700 * 0.67 + 1500 * 0.33
    assert pytest.approx(new_ratings["Arsenal"], 0.01) == 1650 * 0.67 + 1500 * 0.33
