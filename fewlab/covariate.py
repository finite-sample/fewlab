"""When the purchased label enters the regression as a covariate.

Everything else in this package assumes the label builds the *outcome*: the unit
level share `y_i = sum_j V_ij a_j` is regressed on features `X`, and the
Horvitz-Thompson estimator of `y` carries its unbiasedness straight through to
the coefficients.

That guarantee does not survive putting the constructed share on the other side
of the equation. Suppose the target is `gamma` in

    z_i = gamma * y_i + x_i' delta + eps_i

and `y` is replaced by an unbiased estimate `yhat = y + u`. The slope
is a ratio, so its expectation can move in either direction. Independent
selection lets us estimate and subtract the expected extra variation in
the denominator. This does not guarantee an unbiased slope.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .estimator import LabelSample, _as_frame, _share_inputs

if TYPE_CHECKING:
    import pandas as pd

    from .counts import CountMatrix
    from .influence import Influence


@dataclass(frozen=True, slots=True)
class ShareEffect:
    """The slope on a label-derived share and its denominator adjustment.

    Attributes:
        coefficient: The requested estimate, equal to `naive` if correction is off.
        naive: The uncorrected estimate, which regresses `z` on `yhat` directly.
        attenuation: Adjusted divided by unadjusted residual sum of squares.
            Dividing `naive` by this factor gives `coefficient`.
        design_variance: The estimated `E[u' M_X u]` that was subtracted.
        diagnostics: Sample size and the residual sum of squares involved.
    """

    coefficient: float
    naive: float
    attenuation: float
    design_variance: float
    diagnostics: dict = field(default_factory=dict)


def estimate_share_effect(
    infl: Influence,
    counts: pd.DataFrame | CountMatrix,
    X: pd.DataFrame,
    sample: LabelSample,
    labels: pd.Series,
    outcome: pd.Series,
    *,
    correct: bool = True,
) -> ShareEffect:
    """Estimate the coefficient on a label-derived share, correcting attenuation.

    Residualizing on the controls, the naive slope is `ytilde'ztilde /
    ytilde'ytilde`. Its denominator is inflated by the design noise, since
    `E[yhat' M_X yhat] = y' M_X y + E[u' M_X u]`, and independent item draws let
    us subtract an unbiased estimate of the second term,

        sum_{j in S} (1 - pi_j) / pi_j^2 * a_j^2 * (v_j' M_X v_j),

    where `v_j` is the exposure to item `j`. For dependent draws this sum
    omits covariance terms. The sample records individual inclusion
    probabilities, which cannot in general recover those terms.

    Args:
        infl: Influence decomposition for the frame.
        counts: The count matrix.
        X: Control matrix, including an intercept.
        sample: The realized label draw, carrying delivered probabilities.
        labels: Observed labels for the sampled entities. Scalar labels only;
            a covariate is one number per unit.
        outcome: The dependent variable `z`, indexed by unit.
        correct: Apply the denominator correction for independent Poisson
            draws or a full census. Set False to return the naive slope
            without adjusting for measurement error.

    Returns:
        The estimate, the naive value, and the attenuation between them.

    Raises:
        ValueError: If correction is requested for a dependent or unknown
            draw, the sample includes unknown entities or missing labels,
            or the slope denominator is nonpositive.

    Note:
        The adjusted slope is still a ratio and may overshoot. Neither the
        direction nor the size of its bias follows from the expected
        denominator alone.
    """
    V_s, Xn, pi, units = _share_inputs(
        infl,
        counts,
        X,
        sample,
        independent=correct,
        predictor=True,
    )
    a = _as_frame(labels, sample.items).to_numpy(float)
    if a.shape[1] != 1:
        raise ValueError("a share requires one label per entity")
    a = a[:, 0]
    y_hat = V_s @ (a / pi)
    z = outcome.reindex(units).to_numpy(float)
    if not np.isfinite(z).all():
        raise ValueError("outcome must supply a finite value for every unit")

    def residualize(v: np.ndarray) -> np.ndarray:
        return v - Xn @ np.linalg.lstsq(Xn, v, rcond=None)[0]

    y_t = residualize(y_hat)
    z_t = residualize(z)
    denom_raw = float(y_t @ y_t)
    if np.linalg.norm(y_t) <= np.finfo(float).eps * max(Xn.shape) * np.linalg.norm(
        y_hat
    ):
        raise ValueError(
            "the share lies in the control span, so the slope denominator is zero"
        )
    naive = float(y_t @ z_t / denom_raw)

    residuals = residualize(V_s)
    leverage = np.einsum("nk,nk->k", residuals, residuals)
    noise = float(np.sum((1.0 - pi) / pi**2 * a**2 * leverage)) if correct else 0.0

    denom = denom_raw - noise
    if denom <= 0:
        raise ValueError(
            f"the estimated design noise ({noise:.4g}) accounts for all of the "
            f"observed variation in the constructed covariate ({denom_raw:.4g}), "
            f"so this draw gives no positive slope denominator"
        )

    return ShareEffect(
        coefficient=float(y_t @ z_t / denom),
        naive=naive,
        attenuation=denom / denom_raw,
        design_variance=noise,
        diagnostics={
            "n_units": len(units),
            "n_labeled": len(sample.items),
            "residual_ss": denom_raw,
        },
    )
