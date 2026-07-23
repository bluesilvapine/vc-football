# Premier League Team Strength Evolution using Elo Ratings (2025–26)

This repository is part of **VC Football**, a collection of rigorous football analytics, data science, and statistical modelling projects.

This project implements a sequential Elo rating model to track the evolution of team strength across the 2024–25 and 2025–26 Premier League seasons. Rather than just using match outcomes (W/D/L), we compare standard Elo with a **Goal-Difference Adjusted Margin-of-Victory (MoV)** Elo model. We evaluate the information lag of the traditional league table and measure Elo's predictive power.

---

## 🚀 How to Run

### 1. Installation
Clone the repository and install requirements:
```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline
To download raw match data, run the sequential Elo simulation, generate statistical reports, and plot the figures:
```bash
python3 -m src.main
```

### 3. Run Tests
Verify the mathematical models and cleaning code:
```bash
python3 -m pytest tests/
```

---

## 📊 Directory Structure

```
vc-football/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                 # Downloaded CSV match logs (from football-data.co.uk)
│   └── processed/           # Processed matches and team rating histories
│
├── src/
│   ├── config.py            # Model parameters (K-factor, HFA, initial ratings)
│   ├── data_loader.py       # Fetching, cleaning, date-parsing, and sorting data
│   ├── elo.py               # Core Elo mathematical calculations
│   ├── simulation.py        # Multi-season sequential processing & roster transition
│   ├── analysis.py          # Volatility, upsets, table comparison, & prediction metrics
│   ├── visualization.py     # Generation of line charts, slopegraphs, and bar charts
│   └── main.py              # E2E pipeline execution script
│
├── notebooks/
│   └── 01_elo_exploration.ipynb  # Interactive walkthrough and exploration
│
├── results/
│   ├── figures/             # High-resolution PNG plots
│   └── reports/             # CSVs and summary txt report
│
└── tests/
    ├── test_elo.py          # Unit tests verifying Elo mathematics
    └── test_data_loader.py  # Unit tests verifying data cleaning and types
```

---

## 📈 Key Findings (2025–26 Season)

*   **Goal-Difference Matters:** The MoV Elo model outperformed the Standard Elo model, yielding a lower Log Loss (**1.0422** vs. **1.0429**) and higher accuracy (**49.21%** vs. **48.42%**) in predicting match outcomes.
*   **The Information Delta ($\Delta$):**
    *   **Sunderland** finished 7th with 54 points but ranked 16th in Elo (1462.59), indicating they were highly fortunate in key match outcomes.
    *   **Nottingham Forest** finished 16th with 44 points but ranked 9th in Elo (1511.10), representing a team that performed much better than their points tally indicated.
*   **Biggest Upset:** Bournemouth's 2-1 away victory over Arsenal on April 11, 2026, which occurred with an expected probability of only **9.05%**.
