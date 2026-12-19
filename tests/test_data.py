
import pandas as pd
import pytest
from data import REQUIRED_COLUMNS, validate


def test_rejects_missing_columns():
    df = pd.DataFrame({"trip_distance": [1.0] * 200_000})
    with pytest.raises(ValueError, match="Missing columns"):
        validate(df)


def test_rejects_too_few_rows():
    df = pd.DataFrame({col: [1] * 10 for col in REQUIRED_COLUMNS})
    with pytest.raises(ValueError, match="Too few rows"):
        validate(df)