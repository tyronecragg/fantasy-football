import pandas as pd
import pytest

from fpl_pipeline import names


def test_mapping_table_integrity():
    df = pd.read_csv(names.NAME_MAPPINGS_CSV)
    assert set(df.columns) == {"type", "name", "name_cleaned"}
    assert set(df["type"]) <= {"player", "team"}
    dupes = df[df.duplicated(subset=["type", "name"], keep=False)]
    assert dupes.empty, f"duplicate mapping keys:\n{dupes}"


def test_known_mappings_applied():
    s = pd.Series(["David Raya Martin", "Unknown Player"])
    out = names.apply_player_names(s)
    assert out.tolist() == ["David Raya", "Unknown Player"]
    t = pd.Series(["Tottenham", "Nottingham Forest", "Arsenal"])
    assert names.apply_team_names(t).tolist() == ["Spurs", "Nott'm Forest", "Arsenal"]
