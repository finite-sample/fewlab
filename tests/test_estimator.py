"""Unbiasedness, variance, and coverage -- each with a partner that must fail.

A test that only checks a correct estimator passes is not evidence. Every
statistical claim here is paired with a deliberately broken version that the
same gate has to catch, so that a gate which has quietly stopped measuring
anything shows up as a passing falsification test rather than as silence.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from simcheck import (
    Estimate,
    assert_coverage,
    assert_se_calibrated,
    assert_unbiased,
    monte_carlo,
)

from fewlab import Ranking, Study, estimate, trim_alpha
from tests.fixtures import exact_truth, one_hot_labels, panel

REPS = 1200
BUDGET = 45


@pytest.fixture(scope="module")
def population() -> tuple[Study, pd.DataFrame, np.ndarray]:
    """A fixed finite population with known labels.

    Labels are held fixed across replicates on purpose. Redrawing them each time
    would let an estimator that ignores the design look unbiased, because the
    label noise would average away the very quantity the weights exist to
    correct.

    Returns:
        The study, its true labels, and the exact complete-label truth.
    """
    counts, X = panel(n=300, m=120, seed=31)
    study = Study(counts, X)
    labels = one_hot_labels(study.influence.items, classes=2, seed=32)
    return study, labels, exact_truth(study, labels)


def _replicate(study, labels, row, col, *, weights_of_one=False, **kwargs):
    """Build a replicate function for simcheck.

    Args:
        study: The study.
        labels: True labels.
        row: Coefficient row to extract.
        col: Label class to extract.
        weights_of_one: Ignore the design and weight every label by one.
        **kwargs: Forwarded to `estimate`.

    Returns:
        A callable taking a generator and returning a simcheck Estimate.
    """
    design = study.design(BUDGET)

    def run(rng: np.random.Generator) -> Estimate:
        sample = study.draw(design, random_state=rng, fixed_size=False)
        alpha = sample.probabilities if weights_of_one else kwargs.pop("alpha", 1.0)
        est = estimate(
            study.influence, sample, labels.loc[sample.items], alpha=alpha, **kwargs
        )
        value = float(est.coefficients.iloc[row, col])
        se = float(est.design_se.iloc[row, col])
        return Estimate(
            value=value,
            standard_error=se,
            lower=value - 1.96 * se,
            upper=value + 1.96 * se,
        )

    return run


@pytest.mark.parametrize("row", [0, 1, 2])
def test_horvitz_thompson_is_unbiased_coefficient_by_coefficient(
    row, population
) -> None:
    """Each coefficient separately, so canceling biases cannot hide."""
    study, labels, B = population
    result = monte_carlo(
        _replicate(study, labels, row, 0), truth=float(B[row, 0]), reps=REPS, seed=5
    )
    assert_unbiased(result, label=f"coefficient {row}")


def test_ignoring_the_design_is_caught_as_biased(population) -> None:
    """The falsification partner: weights of one must trip the same gate.

    If this ever stops failing, the unbiasedness tests above have stopped
    measuring anything.
    """
    study, labels, B = population
    result = monte_carlo(
        _replicate(study, labels, 0, 0, weights_of_one=True),
        truth=float(B[0, 0]),
        reps=REPS,
        seed=5,
    )
    with pytest.raises(AssertionError):
        assert_unbiased(result, label="unweighted")


def test_the_reported_standard_error_matches_the_actual_spread(population) -> None:
    """Poisson draws, where the reported variance is exact rather than a bound."""
    study, labels, B = population
    result = monte_carlo(
        _replicate(study, labels, 1, 0), truth=float(B[1, 0]), reps=REPS, seed=6
    )
    assert_se_calibrated(result, label="design se")


def test_the_intervals_cover_at_their_nominal_rate(population) -> None:
    """A standard error nobody can build an interval from is not useful."""
    study, labels, B = population
    result = monte_carlo(
        _replicate(study, labels, 1, 0), truth=float(B[1, 0]), reps=REPS, seed=7
    )
    assert_coverage(result, nominal=0.95, label="design interval")


def test_a_fixed_size_draw_is_covered_conservatively(population) -> None:
    """Poisson SEs are conservative on this population's cube draws.

    This empirical property is specific to the fixture, not a universal bound
    for fixed-size designs with arbitrary signed contributions.
    """
    study, labels, _ = population
    design = study.design(BUDGET)
    rng = np.random.default_rng(8)
    values, ses = [], []
    for _ in range(400):
        sample = study.draw(design, random_state=rng, fixed_size=True)
        est = estimate(
            study.influence, sample, labels.loc[sample.items], variance="poisson"
        )
        values.append(float(est.coefficients.iloc[1, 0]))
        ses.append(float(est.design_se.iloc[1, 0]))
    spread = float(np.std(values, ddof=1))
    reported = float(np.mean(ses))
    assert reported > spread, (
        f"the Poisson variance under-reports a cube draw: {reported:.5f} "
        f"vs actual spread {spread:.5f}"
    )
    assert len({len(v) for v in [values]}) == 1


def test_a_useless_proxy_costs_variance_and_never_bias(population) -> None:
    """The difference estimator is unbiased whatever the proxy claims.

    The proxy here is deliberately wrong -- it predicts the opposite class -- so
    if the correction term were doing anything other than what the algebra says,
    this would show up as bias rather than as extra noise.
    """
    study, labels, B = population
    nonsense = pd.DataFrame(
        1.0 - labels.to_numpy(), index=labels.index, columns=labels.columns
    )
    result = monte_carlo(
        _replicate(study, labels, 1, 0, proxy=nonsense),
        truth=float(B[1, 0]),
        reps=REPS,
        seed=9,
    )
    assert_unbiased(result, label="adversarial proxy")


def test_a_good_proxy_buys_a_smaller_standard_error(population) -> None:
    """The point of the proxy is variance; check it actually delivers."""
    study, labels, B = population
    rng = np.random.default_rng(10)
    noisy = labels.to_numpy() * 0.85 + 0.075
    flip = rng.random(len(labels)) < 0.1
    noisy[flip] = 1.0 - noisy[flip]
    good = pd.DataFrame(noisy, index=labels.index, columns=labels.columns)

    design = study.design(BUDGET)
    plain, assisted = [], []
    r = np.random.default_rng(11)
    for _ in range(300):
        sample = study.draw(design, random_state=r, fixed_size=False)
        obs = labels.loc[sample.items]
        plain.append(
            float(estimate(study.influence, sample, obs).coefficients.iloc[1, 0])
        )
        assisted.append(
            float(
                estimate(study.influence, sample, obs, proxy=good).coefficients.iloc[
                    1, 0
                ]
            )
        )
    B10 = float(B[1, 0])
    mse_plain = float(np.mean((np.array(plain) - B10) ** 2))
    mse_assisted = float(np.mean((np.array(assisted) - B10) ** 2))
    assert mse_assisted < mse_plain, (
        f"proxy did not help: {mse_assisted:.6f} vs {mse_plain:.6f}"
    )


def test_the_bias_bound_actually_bounds_the_bias(population) -> None:
    """Shrinkage is only defensible if its price is stated correctly."""
    study, labels, B = population
    design = study.design(BUDGET)
    rng = np.random.default_rng(12)
    errors, bounds = [], []
    for _ in range(300):
        sample = study.draw(design, random_state=rng, fixed_size=False)
        alpha = trim_alpha(sample, weight_cap=5.0)
        est = estimate(study.influence, sample, labels.loc[sample.items], alpha=alpha)
        errors.append(est.coefficients.to_numpy() - B)
        bounds.append(est.bias_bound)
    realized = float(np.linalg.norm(np.mean(errors, axis=0)))
    claimed = float(np.mean(bounds))
    assert claimed > 0, "trimming produced no bias bound at all"
    assert realized <= claimed, (
        f"actual bias {realized:.4f} exceeded the stated bound {claimed:.4f}"
    )


def test_no_shrinkage_reports_no_bias(population) -> None:
    """The default must advertise itself as unbiased."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=13, fixed_size=False)
    est = estimate(study.influence, sample, labels.loc[sample.items])
    assert est.bias_bound == 0.0
    assert est.diagnostics["unbiased"] is True


def test_a_ranking_cannot_be_estimated_from(population) -> None:
    """The central repair, enforced by the type rather than by documentation."""
    study, labels, _ = population
    ranking = study.rank(BUDGET)
    assert isinstance(ranking, Ranking)
    with pytest.raises(TypeError, match="LabelSample"):
        study.estimate(ranking, labels.loc[ranking.items])
    with pytest.raises(NotImplementedError, match="cannot be converted"):
        ranking.to_design(BUDGET)


def test_a_bare_list_of_entities_is_refused(population) -> None:
    """A set of names does not say how it was chosen, so it cannot be weighted."""
    study, labels, _ = population
    with pytest.raises(TypeError, match="LabelSample"):
        study.estimate(list(labels.index[:BUDGET]), labels.iloc[:BUDGET])


def test_missing_labels_are_refused_rather_than_dropped(population) -> None:
    """Dropping a sampled entity biases the estimate by its contribution."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=14, fixed_size=False)
    partial = labels.loc[sample.items].iloc[:-1]
    with pytest.raises(ValueError, match="missing"):
        estimate(study.influence, sample, partial)


def test_both_variance_components_are_reported(population) -> None:
    """The budget moves one of them and not the other; say which."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=15, fixed_size=False)
    est = study.estimate(sample, labels.loc[sample.items], row_model_se=True)
    assert est.regression_se is not None
    assert est.total_se is not None
    total = est.total_se.to_numpy()
    assert np.all(total >= est.design_se.to_numpy() - 1e-12)
    assert np.all(total >= est.regression_se.to_numpy() - 1e-12)
    assert 0.0 <= est.diagnostics["variance_ratio"] <= 1.0


def test_summary_uses_design_uncertainty_for_the_finite_frame(population) -> None:
    """The default test statistic must condition on the observed row frame."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=15)
    est = study.estimate(sample, labels.loc[sample.items])
    row = est.summary().iloc[0]
    assert row["t"] == pytest.approx(row["coefficient"] / row["design_se"])
    assert pd.isna(row["total_se"])
    assert row["variance_method"] == "poisson"
    assert row["variance_status"] == "design-unbiased variance"


def test_shrinkage_does_not_claim_unbiased_variance(population) -> None:
    """A changed correction weight needs a qualified variance label."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=15)
    est = study.estimate(sample, labels.loc[sample.items], alpha=0.9)
    assert est.summary().iloc[0]["variance_status"] == "approximate"
    assert not est.diagnostics["unbiased"]


def test_an_empty_poisson_draw_keeps_the_point_estimate_but_has_no_se(
    population,
) -> None:
    """A zero-label draw is possible even when every entity has positive pi."""
    study, labels, _ = population
    sample = study.draw(study.design(0.1), random_state=0)
    assert len(sample) == 0
    observed = labels.loc[sample.items]
    plain = study.estimate(sample, observed)
    np.testing.assert_array_equal(plain.coefficients.to_numpy(), 0.0)
    assert plain.design_se.isna().all().all()
    assert plain.regression_se is None
    assert plain.diagnostics["variance_ratio"] is None

    proxy = labels * 0.5
    with_proxy = study.estimate(sample, observed, proxy=proxy)
    np.testing.assert_allclose(
        with_proxy.coefficients.to_numpy(),
        study.influence.H @ proxy.to_numpy(),
    )
    assert with_proxy.design_se.isna().all().all()


def test_a_saturated_cube_draw_does_not_report_zero_uncertainty(population) -> None:
    """One random label cannot identify a balanced residual variance."""
    study, labels, _ = population
    sample = study.draw(study.design(1), random_state=0, fixed_size=True)
    assert len(sample) == 1
    assert sample.probabilities.loc[sample.items[0]] < 1
    est = study.estimate(sample, labels.loc[sample.items], row_model_se=True)
    assert est.design_se.isna().all().all()
    assert est.regression_se is None
    assert np.isfinite(est.coefficients.to_numpy()).all()


def test_auto_variance_requires_a_recorded_draw_method(population) -> None:
    """A caller-made sample must name its design before getting an automatic SE."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=17)
    unknown = replace(sample, method="unknown")
    with pytest.raises(ValueError, match="cannot choose a variance estimator"):
        estimate(study.influence, unknown, labels.loc[sample.items])


def test_poisson_row_model_correction_matches_the_design_formula(population) -> None:
    """The optional model SE must subtract the published Poisson noise term."""
    study, labels, _ = population
    sample = study.draw(study.design(90), random_state=2)
    est = study.estimate(sample, labels.loc[sample.items], row_model_se=True)
    items = pd.Index(study.influence.items)
    pos = items.get_indexer(sample.items)
    counts = study.counts
    totals = counts.row_totals()
    shares = counts.dense_columns(pos) / totals[:, None]
    X = study.X.to_numpy(float)
    residual_shares = shares - X @ np.linalg.lstsq(X, shares, rcond=None)[0]
    pi = sample.probabilities.reindex(sample.items).to_numpy(float)
    observed = labels.loc[sample.items].to_numpy(float)
    noise = np.sum(
        (1 - pi)[:, None]
        / pi[:, None] ** 2
        * observed**2
        * np.sum(residual_shares**2, axis=0)[:, None],
        axis=0,
    )
    fitted = est.fitted.to_numpy()
    residual = fitted - X @ np.linalg.lstsq(X, fitted, rcond=None)[0]
    sigma2 = np.maximum(
        0, (np.sum(residual**2, axis=0) - noise) / (len(X) - X.shape[1])
    )
    expected = np.sqrt(np.diag(np.linalg.pinv(X.T @ X))[:, None] * sigma2[None, :])
    np.testing.assert_allclose(est.regression_se.to_numpy(), expected)


def test_cube_row_model_correction_changes_with_variance_estimator(population) -> None:
    """The combined SE must use the same design approximation as design_se."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=2, fixed_size=True)
    observed = labels.loc[sample.items]
    balanced = study.estimate(sample, observed, row_model_se=True)
    poisson = study.estimate(sample, observed, variance="poisson", row_model_se=True)
    assert balanced.diagnostics["variance"] == "balanced"
    assert not np.allclose(balanced.regression_se, poisson.regression_se)


# At small budgets some draws legitimately trip the advisory that design noise
# exceeds the residual variance; this test is about something else.
@pytest.mark.filterwarnings("ignore:design noise accounts:UserWarning")
def test_spending_more_shrinks_only_the_design_component(population) -> None:
    """The stopping rule depends on this being true; check it is."""
    study, labels, _ = population
    ratios = []
    for budget in (20, 60, 110):
        sample = study.draw(study.design(budget), random_state=16, fixed_size=False)
        est = study.estimate(sample, labels.loc[sample.items], row_model_se=True)
        ratios.append(est.diagnostics["variance_ratio"])
    assert ratios[0] > ratios[-1], (
        f"design share of variance did not fall with budget: {ratios}"
    )


VARIANCE_REPS = 900


def _variance_ratios(study, labels, fixed_size: bool, reps: int) -> dict:
    """Measure `E[v_hat] / Var(B_hat)` for each variance estimator.

    Args:
        study: The study.
        labels: True labels.
        fixed_size: Whether to draw with the cube method.
        reps: Replicates.

    Returns:
        Median ratio per variance estimator; 1.0 is exactly right.
    """
    design = study.design(BUDGET)
    rng = np.random.default_rng(21)
    values: list[np.ndarray] = []
    var: dict[str, list[np.ndarray]] = {"poisson": [], "hajek": [], "balanced": []}
    for _ in range(reps):
        sample = study.draw(design, random_state=rng, fixed_size=fixed_size)
        if len(sample) == 0:
            continue
        obs = labels.loc[sample.items]
        values.append(
            estimate(study.influence, sample, obs).coefficients.to_numpy().ravel()
        )
        for name in var:
            var[name].append(
                estimate(study.influence, sample, obs, variance=name)
                .design_se.to_numpy()
                .ravel()
                ** 2
            )
    truth = np.array(values).var(axis=0)
    return {
        name: float(np.median(np.array(v).mean(axis=0) / truth))
        for name, v in var.items()
    }


def test_the_poisson_variance_is_exact_for_a_poisson_draw(population) -> None:
    """The default has to be right on the design it is derived for."""
    study, labels, _ = population
    ratios = _variance_ratios(study, labels, fixed_size=False, reps=VARIANCE_REPS)
    assert 0.9 < ratios["poisson"] < 1.1, ratios


def test_the_poisson_variance_is_conservative_for_a_cube_draw(population) -> None:
    """The package calls it conservative; measure that rather than assert it."""
    study, labels, _ = population
    ratios = _variance_ratios(study, labels, fixed_size=True, reps=VARIANCE_REPS // 2)
    assert ratios["poisson"] > 1.3, (
        f"the Poisson variance is no longer conservative under a cube draw "
        f"({ratios['poisson']:.2f}); the documentation says it is"
    )


def test_the_balanced_variance_recovers_what_conservatism_costs(population) -> None:
    """The reason to have it: a cube interval should not be twice as wide as it needs.

    The gate is deliberately tight. A scalar degrees-of-freedom correction such
    as `k/(k-q)` passes a loose band while understating the variance by about a
    fifth, which is how the earlier implementation looked correct for longer
    than it was. Only the leverage correction lands inside this one.
    """
    study, labels, _ = population
    ratios = _variance_ratios(study, labels, fixed_size=True, reps=VARIANCE_REPS // 2)
    assert ratios["balanced"] < ratios["hajek"] < ratios["poisson"], ratios
    assert 0.85 < ratios["balanced"] < 1.15, ratios


def test_the_leverage_correction_beats_the_scalar_one_it_replaced(population) -> None:
    """The falsification partner for the correction itself.

    A shared factor such as `k/(k-q)` is the natural first implementation and it
    is the right correction only when the residuals are homoskedastic. The
    inclusion probabilities here span orders of magnitude, so leverage does too.
    The two agree when few entities sit at certainty and diverge as the core
    grows, which is why this runs at a budget large enough to build one, and
    compares them on identical draws rather than against fixed thresholds.
    """
    study, labels, _ = population
    budget = 80
    design = study.design(budget)
    rng = np.random.default_rng(31)
    items = list(study.influence.items)
    q = study.influence.n_features + 1
    values, scalar, leverage = [], [], []
    for _ in range(400):
        sample = study.draw(design, random_state=rng, fixed_size=True)
        if len(sample) == 0:
            continue
        pos = np.array([items.index(i) for i in sample.items])
        pi = sample.probabilities.reindex(sample.items).to_numpy()
        obs = labels.loc[sample.items].to_numpy()
        contrib = (
            np.einsum("pk,kq->kqp", study.influence.H[:, pos], obs).reshape(len(pi), -1)
            / pi[:, None]
        )
        values.append(contrib.sum(axis=0))

        k = len(pi)
        mat = np.c_[np.ones(k), (study.influence.G[:, pos] / pi).T]
        base = 1.0 - pi
        root = np.sqrt(base)[:, None]
        whitened = mat * root
        pinv = np.linalg.pinv(whitened.T @ whitened)
        resid = contrib - mat @ (pinv @ (whitened.T @ (contrib * root)))
        lev = np.clip(np.einsum("ki,ij,kj->k", whitened, pinv, whitened), 0.0, 1 - 1e-9)
        scalar.append(np.diag((resid * (base * k / max(k - q, 1))[:, None]).T @ resid))
        leverage.append(np.diag((resid * (base / (1 - lev))[:, None]).T @ resid))

    truth = np.array(values).var(axis=0)
    r_scalar = float(np.median(np.array(scalar).mean(axis=0) / truth))
    r_leverage = float(np.median(np.array(leverage).mean(axis=0) / truth))
    assert abs(r_leverage - 1) < abs(r_scalar - 1), (
        f"the leverage correction is no better than the scalar one it replaced: "
        f"{r_leverage:.3f} against {r_scalar:.3f}"
    )
    assert r_scalar < 0.9, (
        f"the scalar correction is no longer visibly biased ({r_scalar:.3f}), so "
        f"this test no longer measures the difference it was written for"
    )


def test_the_fixed_size_estimators_understate_a_poisson_draw(population) -> None:
    """The falsification partner: using the wrong one has to be visibly wrong.

    If `balanced` were quietly correct on a Bernoulli draw too, the distinction
    the API asks users to make would be pointless, and the warning in the
    docstring would be noise.
    """
    study, labels, _ = population
    ratios = _variance_ratios(study, labels, fixed_size=False, reps=VARIANCE_REPS)
    assert ratios["balanced"] < 0.7, (
        f"the balanced variance no longer understates a Poisson draw "
        f"({ratios['balanced']:.2f}), so the estimators are no longer distinct"
    )


def test_an_unknown_variance_estimator_is_refused(population) -> None:
    """Silently falling back would change the reported uncertainty."""
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=22, fixed_size=False)
    with pytest.raises(ValueError, match="variance must be one of"):
        estimate(study.influence, sample, labels.loc[sample.items], variance="syg")


@pytest.mark.parametrize("excluded", [True, False])
@pytest.mark.parametrize("with_proxy", [True, False])
def test_bias_and_covariance_against_every_possible_draw(excluded, with_proxy):
    from itertools import product

    from fewlab import LabelSample

    items = pd.Index(list("abcd"))
    x = pd.DataFrame({"a": [1.0, 2.0, 1.0, 2.0], "b": [0.0, 1.0, 3.0, 4.0]})
    labels = pd.DataFrame(
        {"u": [0.0, 1.0, 1.0, 0.0], "v": [1.0, 0.0, 0.0, 1.0]}, index=items
    )
    proxy = labels * 0.3 + 0.1 if with_proxy else None
    study = Study(pd.DataFrame(np.eye(4), columns=items), x)
    truth = np.linalg.lstsq(x, labels, rcond=None)[0].T.ravel()
    pi = pd.Series([1.0, 0.2, 0.45, 0.0 if excluded else 0.9], index=items)
    results = []
    for draw in product([False, True], repeat=4):
        probability = np.prod(np.where(draw, pi, 1 - pi))
        if probability == 0:
            continue
        selected = items[list(draw)]
        sample = LabelSample(selected, pi, "manual+poisson")
        result = estimate(
            study.influence, sample, labels.loc[selected[::-1]], proxy=proxy
        )
        assert result.diagnostics["unbiased"] is not excluded
        if excluded:
            assert result.bias_estimate is None
        results.append(
            (
                probability,
                result.coefficients.to_numpy().T.ravel(),
                result.design_cov,
                result.bias_bound,
            )
        )
    weights, coefficients, covariances, bounds = map(
        np.array, zip(*results, strict=True)
    )
    average = weights @ coefficients
    centered = coefficients - average
    actual = centered.T @ np.diag(weights) @ centered
    np.testing.assert_allclose(
        np.average(covariances, axis=0, weights=weights), actual, atol=1e-14
    )
    if excluded:
        assert 0 < np.linalg.norm(average - truth) <= bounds.min() + 1e-14
    else:
        np.testing.assert_allclose(average, truth, atol=1e-14)


@pytest.mark.parametrize("perfect", [True, False])
def test_proxy_bias_equals_change_in_correction(population, perfect):
    study, labels, _ = population
    sample = study.draw(study.design(BUDGET), random_state=15, fixed_size=False)
    observed = labels.loc[sample.items]
    proxy = labels if perfect else labels * 0.4
    plain = study.estimate(sample, observed, proxy=proxy)
    shrunk = study.estimate(sample, observed, proxy=proxy, alpha=0.5)
    expected = shrunk.coefficients - plain.coefficients
    assert shrunk.bias_estimate is not None
    np.testing.assert_allclose(shrunk.bias_estimate, expected, atol=1e-14)
    if perfect:
        assert not expected.to_numpy().any()


@pytest.mark.parametrize("weight_cap", [None, 1.5, 100.0])
def test_unused_item_does_not_change_shrinkage_diagnostics(weight_cap):
    counts = pd.DataFrame(
        {"a": [4, 0, 1, 2], "b": [1, 3, 2, 0], "c": [0, 2, 1, 5], "unused": 0}
    )
    features = pd.DataFrame({"x1": [1, 2, 1, 2], "x2": [0, 1, 3, 4]})
    study = Study(counts, features)
    sample = study.draw(study.design(2), random_state=0)
    assert sample.probabilities["unused"] == 0
    labels = pd.DataFrame({"y": [1, 0, 1, 0]}, index=counts.columns)
    observed = labels.loc[sample.items]
    proxy = labels * 0.4
    plain = study.estimate(sample, observed, proxy=proxy)
    alpha = 0.5 if weight_cap is None else trim_alpha(sample, weight_cap)
    result = study.estimate(sample, observed, proxy=proxy, alpha=alpha)
    assert result.diagnostics["n_unsupported"] == 0
    if weight_cap == 100.0:
        # The cap changes only the multiplier of the unused item.
        assert result.diagnostics["unbiased"]
        np.testing.assert_array_equal(result.coefficients, plain.coefficients)
    else:
        assert result.bias_estimate is not None
        np.testing.assert_allclose(
            result.bias_estimate, result.coefficients - plain.coefficients, atol=1e-14
        )
