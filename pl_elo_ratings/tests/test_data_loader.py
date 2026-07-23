import os
import pandas as pd
import numpy as np
import pytest
from src.data_loader import load_and_clean_matches


def test_load_and_clean_matches(tmp_path):
    # Create a mock CSV content
    csv_data = """Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,Attendance
16/08/2024, Man United , Fulham , 1, 0, H, 73000
17/08/2024, Ipswich , Liverpool , 0, 2, A, 30000
,,,,,
"""
    temp_csv = tmp_path / "test_data.csv"
    temp_csv.write_text(csv_data)
    
    # Load and clean
    df = load_and_clean_matches(str(temp_csv))
    
    # Verify shape and columns
    assert len(df) == 2
    assert "Attendance" not in df.columns
    assert list(df.columns) == ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    
    # Verify formatting and stripping
    assert df.loc[0, "HomeTeam"] == "Man United"
    assert df.loc[0, "AwayTeam"] == "Fulham"
    assert df.loc[1, "HomeTeam"] == "Ipswich"
    
    # Verify date parsing
    assert df.loc[0, "Date"] == pd.Timestamp("2024-08-16")
    assert df.loc[1, "Date"] == pd.Timestamp("2024-08-17")
    
    # Verify goal data types
    assert isinstance(df.loc[0, "FTHG"], (int, np.integer))
    assert df.loc[0, "FTHG"] == 1
    assert df.loc[1, "FTAG"] == 2
