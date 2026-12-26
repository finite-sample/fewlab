"""Small frames with answers that do not require simulation."""

import numpy as np
import pandas as pd
import pytest

from fewlab import (
    LabelSample,
    Study,
    core_plus_tail,
    design_risk,
    estimate_share_effect,
    estimate_superpopulation,
    row_se_min_labels,
    simple_random,
)
from fewlab.cube import scale_pi_to_budget


@pytest.fixture
def frame():
    counts = pd.DataFrame([[3, 1], [1, 3], [1, 1]], columns=list("ab"))
    X = pd.DataFrame({"const": np.ones(3)})
    study = Study(counts, X)
    sample = study.draw(study.design(2, method="srs"), random_state=5)
    labels = pd.Series({"a": 1, "b": 0})
    return study, counts, X, sample, labels


def test_repeated_cells_equal_their_sum(frame):
    study, _, X, _, labels = frame
    rows = pd.DataFrame(
        {"i": [0, 0, 0, 1, 1, 2, 2], "j": list("aababab"), "n": [1, 2, 1, 1, 3, 1, 1]}
    )
    long = Study.from_long(rows, X, unit="i", entity="j", count="n")
    sample = long.draw(long.design(2, method="srs"))
    assert long.frame_fingerprint == study.frame_fingerprint
    np.testing.assert_allclose(
        long.estimate(sample, labels).fitted.iloc[:, 0], [0.75, 0.25, 0.5]
    )
    np.testing.assert_allclose(long.influence.v_norm2, [14 / 16, 14 / 16])


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan])
def test_invalid_counts(frame, bad):
    _, counts, X, _, _ = frame
    with pytest.raises(ValueError, match="counts"):
        Study(counts.astype(float).mask(counts == 3, bad), X)


def test_gls_rejects_dependent_draw(frame):
    study, counts, X, _, labels = frame
    draw = study.draw(study.design(1, method="srs"), fixed_size=True, random_state=1)
    with pytest.raises(ValueError, match="independent"):
        estimate_superpopulation(study.influence, counts, X, draw, labels)


@pytest.mark.parametrize(
    "problem", ["zero", "duplicate", "certainty", "unsupported", "order"]
)
def test_impossible_or_misaligned_draw(frame, problem):
    study, counts, X, sample, labels = frame
    pi = sample.probabilities.copy()
    items = sample.items
    if problem == "zero":
        pi.loc["b"] = 0
    elif problem == "duplicate":
        items = pd.Index(list("aab"))
    elif problem == "order":
        counts = counts.iloc[:, ::-1]
    else:
        items = pd.Index(["a"])
        if problem == "unsupported":
            pi.loc["b"] = 0
    draw = LabelSample(items, pi, "manual+poisson")
    args = (study.influence, counts, X, draw, labels)
    with pytest.raises(
        ValueError, match=r"probability|probabilities|unique|certainty|frame"
    ):
        estimate_share_effect(*args, pd.Series([0.75, 0.25, 0.5]))
    with pytest.raises(
        ValueError, match=r"probability|probabilities|unique|certainty|frame"
    ):
        estimate_superpopulation(*args)


def test_constant_share_has_no_slope(frame):
    study, counts, X, sample, labels = frame
    with pytest.raises(ValueError, match="denominator"):
        estimate_share_effect(
            study.influence, counts, X, sample, labels * 0 + 1, pd.Series([1, 2, 3])
        )


def test_series_follow_keys(frame):
    study = frame[0]
    scores = pd.Series({"a": 1.0, "b": 4.0})
    assert design_risk(scores, pd.Series({"b": 1.0, "a": 0.25})) == pytest.approx(3)
    np.testing.assert_allclose(study.scores(label_norms=scores[::-1]), [0.25, 1])
    pi = row_se_min_labels(
        pd.DataFrame(np.eye(2), index=["a", "b"]), pd.Series({"b": 0.5, "a": 0.01})
    )
    assert pi.iloc[0] >= 1 / 1.01 - 1e-6


@pytest.mark.parametrize("method", ["srs", "core_plus_tail"])
def test_integer_design_does_not_round_down(frame, method):
    with pytest.raises(ValueError, match="integer"):
        frame[0].design(1.9, method=method)
    with pytest.raises(ValueError, match="cost"):
        frame[0].design(1, method=method, cost=4)


@pytest.mark.parametrize("design", [simple_random, core_plus_tail])
def test_no_silent_drop_of_invalid_scores(design):
    with pytest.raises(ValueError, match="scores"):
        design(pd.Series([1.0, np.nan]), 1)


def test_census_cannot_include_an_impossible_item():
    with pytest.raises(ValueError, match="positive probability"):
        scale_pi_to_budget(np.array([0.0, 1.0]), 2)


def test_multiindex_units_and_numeric_entities(frame):
    _, counts, X, _, _ = frame
    counts.columns = [10, 20]
    counts.index = X.index = pd.MultiIndex.from_tuples([(0, 1), (0, 2), (1, 1)])
    study = Study(counts, X)
    norms = pd.Series({20: 4, 10: 1})
    np.testing.assert_allclose(study.scores(label_norms=norms), [0.25, 1])
    sample = study.draw(study.design(2))
    fit = study.estimate(sample, pd.Series({"10": 1, "20": 0}))
    np.testing.assert_allclose(fit.fitted.iloc[:, 0], [0.75, 0.25, 0.5])


def test_only_active_entities_need_be_certain(frame):
    _, counts, X, _, labels = frame
    counts["unused"] = 0
    study = Study(counts, X)
    draw = study.draw(study.design(2), fixed_size=True)
    args = study.influence, counts, X, draw, labels
    fit = estimate_share_effect(*args, pd.Series([0.75, 0.25, 0.5]))
    assert fit.design_variance == 0
    assert fit.coefficient == pytest.approx(1)
    assert estimate_superpopulation(*args).coefficients.iloc[0, 0] == pytest.approx(0.5)


def test_full_cost_budget_produces_exact_certainties():
    from fewlab import poisson_pps

    scores = pd.Series(np.random.default_rng(17).random(4))
    assert (poisson_pps(scores, 4).probabilities == 1).all()


def test_duplicate_sparse_coordinates(frame):
    from fewlab.counts import CountMatrix

    study, counts, _, _, _ = frame
    sparse = CountMatrix(
        np.array([0, 0, 0, 1, 1, 2, 2]),
        np.array([0, 0, 1, 0, 1, 0, 1]),
        np.array([1, 2, 1, 1, 3, 1, 1]),
        counts.index,
        counts.columns,
    )
    np.testing.assert_allclose(sparse.dense_columns(np.arange(2)), counts)
    np.testing.assert_allclose(
        sparse.column_sq_norms(1 / sparse.row_totals()), study.influence.v_norm2
    )


def test_unsampled_multiplier_can_be_missing(frame):
    study, _, _, _, labels = frame
    draw = study.draw(study.design(1, method="srs"), random_state=2, fixed_size=True)
    alpha = pd.Series(1.0, index=draw.items).reindex(labels.index)
    fit = study.estimate(draw, labels, alpha=alpha)
    np.testing.assert_allclose(
        fit.coefficients, study.estimate(draw, labels).coefficients
    )


def test_integer_keys_in_risk(frame):
    _, counts, X, _, _ = frame
    counts.columns = [20, 10]
    scores = Study(counts, X).scores()
    pi = row_se_min_labels(counts, 0.05)
    assert design_risk(scores, pi[::-1]) == pytest.approx(
        design_risk(scores.to_numpy(), pi.to_numpy())
    )


def test_cost_census_rounding():
    from fewlab import poisson_pps

    rng = np.random.default_rng(407)
    for _ in range(30):
        cost = rng.random(7)
        scores = pd.Series(rng.random(7))
        design = poisson_pps(scores, sum(cost), cost=cost)
        np.testing.assert_array_equal(design.probabilities, np.ones(7))
        np.testing.assert_array_equal(scale_pi_to_budget(cost, 7), np.ones(7))


def test_exposure_in_control_span_does_not_need_a_label():
    counts = pd.DataFrame([[1, 0, 1], [0, 1, 1]], columns=list("abc"))
    X = pd.DataFrame({"const": [1, 1]})
    study = Study(counts, X)
    sample = study.draw(study.design(2, loss="regressor"), fixed_size=True)
    assert list(sample.items) == ["a", "b"]
    labels = pd.Series({"a": 1, "b": 0})
    result = estimate_share_effect(
        study.influence, counts, X, sample, labels, pd.Series([1, 0])
    )
    assert result.coefficient == pytest.approx(2)
    with pytest.raises(ValueError, match="positive inclusion"):
        estimate_superpopulation(study.influence, counts, X, sample, labels)


def test_norms_follow_whole_multiindex_item_keys(frame):
    _, counts, X, _, _ = frame
    counts.columns = pd.MultiIndex.from_tuples([(1, "a"), (2, "b")])
    study = Study(counts, X)
    norms = pd.Series([1.0, 4.0], index=counts.columns)
    np.testing.assert_allclose(study.scores(label_norms=norms[::-1]), [0.25, 1])
    design = study.design(1, label_norms=norms)
    np.testing.assert_allclose(design.probabilities, [1 / 3, 2 / 3])
