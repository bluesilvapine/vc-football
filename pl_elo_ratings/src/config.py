# Configuration constants for the Elo ratings model

# Default starting Elo rating for an average team
INITIAL_ELO = 1500

# Home Field Advantage rating boost (added to the home team's rating during expectations calculation)
HOME_FIELD_ADVANTAGE = 90.0

# K-factor determines the maximum rating change per match
DEFAULT_K_FACTOR = 20.0

# Off-season regression-to-the-mean factor (how much ratings regress towards 1500 between seasons)
# E.g., 0.33 means a team's rating is pulled 33% closer to 1500.
OFFSEASON_REGRESSION_FACTOR = 0.33

# Initial Elo assigned to newly promoted Championship teams
PROMOTED_TEAM_ELO = 1400.0

# Mapping of season names to their data URLs on football-data.co.uk
DATA_URLS = {
    "2024-25": "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    "2025-26": "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
}
