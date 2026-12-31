"""Checks for the demographic coding in the browsing extract."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

BUILDER = Path(__file__).parents[1] / "benchmarks" / "build_yg_extract.py"


@pytest.mark.parametrize(
    ("birth_year", "group"),
    [
        (1957, "65+"),
        (1958, "50-64"),
        (1972, "50-64"),
        (1973, "35-49"),
        (1987, "35-49"),
        (1988, "25-34"),
        (1997, "25-34"),
        (1998, None),
    ],
)
def test_age_groups_use_the_age_reached_in_2022(
    birth_year: int, group: str | None
) -> None:
    """Under 25 is the reference group, so it has no indicator of its own."""
    spec = importlib.util.spec_from_file_location("build_yg_extract", BUILDER)
    assert spec is not None
    assert spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    profile = pd.DataFrame(
        {"caseid": [1], "gender": [1], "race": [1], "educ": [1]}
    ).assign(birthyr=birth_year)

    features = builder.build_features(profile).loc[1]

    ages = features.filter(like="age_")
    assert list(ages[ages == 1].index) == ([f"age_{group}"] if group else [])
