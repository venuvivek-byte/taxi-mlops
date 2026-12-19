import pandas as pd
from features import add_features, to_dicts


def make_ride():
    return pd.DataFrame({"PULocationID": [161], "DOLocationID": [236], "trip_distance": [2.5]})


def test_pu_do_uses_underscore():
    out = add_features(make_ride())
    assert out["PU_DO"].iloc[0] == "161_236"


def test_add_features_does_not_change_input():
    df = make_ride()
    add_features(df)
    assert "PU_DO" not in df.columns


def test_to_dicts_format():
    df = add_features(make_ride())
    assert to_dicts(df, ["PU_DO"], ["trip_distance"]) == [{"PU_DO": "161_236", "trip_distance": 2.5}]