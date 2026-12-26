"""Balanced sampling that delivers the inclusion probabilities it promises.

Everything fewlab estimates is weighted by ``1 / pi``, which is unbiased only if
item ``j`` really is included with probability ``pi[j]``. Two things make that
hard to arrange at once:

* **Fixed size.** The sample must contain exactly ``budget`` items, so the
  inclusion indicators cannot be independent.
* **Balance.** The point of the exercise is to make the sample representative --
  ``sum_j (I_j / pi_j - 1) g_j`` near zero -- which correlates the indicators
  further.

The obvious approaches sacrifice the first requirement to get the other two. A
draw of ``budget`` items without replacement with probabilities *proportional to*
``pi`` (``rng.choice(..., replace=False, p=pi)``) does not have inclusion
probabilities ``pi``: successive draws condition on what came before, and the
gap is large, not a rounding artifact. On the package's own test fixture that
draw gave items with ``pi == 1`` an inclusion rate of 0.75. Repairing a sample by
greedily swapping items to improve balance is worse still, since the swap
decisions depend on the data and distort ``pi`` further -- the same fixture fell
to 0.45.

The cube method solves all three at once. Write the problem geometrically: the
vector of inclusion probabilities is a point in the cube ``[0, 1]^m``, and a
sample is a vertex. Balance and fixed size are linear constraints, so they cut
out an affine subspace through that point.

**Flight phase.** Repeatedly take a random step along a direction lying in the
null space of the constraint matrix, as far as the cube permits, choosing between
the two directions with probabilities that make the walk a martingale. Because
the step stays in the null space the constraints hold exactly throughout; because
the walk is a martingale the expectation is exactly the ``pi`` we started with;
and because each step runs until it hits a face, at least one coordinate is
settled to 0 or 1 every iteration. The whole flight is therefore O(m) steps.

**Landing phase.** The flight stalls once fewer coordinates remain unsettled than
there are constraints. The remaining constraints are then dropped one at a time,
least important first, and the flight resumes. Balance degrades gracefully;
``pi`` and the fixed size do not degrade at all, because the sample-size
constraint is the last one standing and is never dropped.

Reference:
    Deville, J.-C. and Tille, Y. (2004). Efficient balanced sampling: the cube
    method. *Biometrika* 91(4), 893-912.
"""

from __future__ import annotations

import numpy as np

__all__ = ["cube_sample", "scale_pi_to_budget"]

# A coordinate this close to a face of the cube is treated as having landed on
# it. Steps are computed to reach a face exactly, so the slack absorbs rounding
# only -- it is not a convergence tolerance.
LANDED: float = 1e-9


def scale_pi_to_budget(
    pi: np.ndarray, budget: int, *, max_iter: int = 1000
) -> np.ndarray:
    """Rescale inclusion probabilities to sum to ``budget``, respecting the cap.

    ``sum(pi)`` is the expected sample size, so a fixed-size design of ``budget``
    items is only coherent when the probabilities sum to ``budget``. Scaling by a
    constant would push large entries above one, which is not a probability, so
    entries that would exceed one are pinned there and the remaining budget is
    redistributed over the rest. Repeating that to a fixed point is the standard
    construction, and it terminates because each pass pins at least one entry.

    Args:
        pi: Non-negative target probabilities.
        budget: Desired sample size, at most ``len(pi)``.
        max_iter: Guard on the redistribution loop.

    Returns:
        np.ndarray: Probabilities in ``[0, 1]`` summing to ``budget``.

    Raises:
        ValueError: If ``budget`` is negative, exceeds the number of items, or
            exceeds the number of items with positive probability.

    Examples:
    >>> import numpy as np
    >>> scaled = scale_pi_to_budget(np.array([0.9, 0.2, 0.2, 0.2]), 2)
    >>> bool(np.isclose(scaled.sum(), 2.0))
    True
    >>> bool((scaled <= 1.0).all())
    True
    """
    values = np.asarray(pi, dtype=float)
    n_items = values.size
    if not 0 <= budget <= n_items:
        raise ValueError(f"budget must be in [0, {n_items}], got {budget}")
    if budget == 0:
        return np.zeros(n_items)

    # An item with zero probability is never selected, and scaling leaves it at
    # zero, so the budget has to fit inside the items that can actually carry it.
    # Without this the redistribution loop runs out of free mass and returns a
    # vector summing to less than the budget, which then yields a sample quietly
    # smaller than the one asked for.
    selectable = int((values > 0).sum())
    if budget > selectable:
        raise ValueError(
            f"budget {budget} exceeds the {selectable} items with positive "
            "probability; items with zero probability can never be selected"
        )

    if budget == selectable:
        return (values > 0).astype(float)

    scaled = np.clip(values, 0.0, 1.0)
    pinned = np.zeros(n_items, dtype=bool)
    for _ in range(max_iter):
        free = ~pinned
        remaining = budget - float(pinned.sum())
        free_mass = float(scaled[free].sum())
        if free_mass <= 0.0:
            break
        scaled[free] = scaled[free] * (remaining / free_mass)
        over = free & (scaled >= 1.0)
        if not over.any():
            break
        scaled[over] = 1.0
        pinned |= over
    return np.clip(scaled, 0.0, 1.0)


def _unsettled(state: np.ndarray) -> np.ndarray:
    """Positions still strictly inside the cube.

    Args:
        state: Current coordinates.

    Returns:
        np.ndarray: Indices whose value is neither 0 nor 1.
    """
    return np.flatnonzero((state > LANDED) & (state < 1.0 - LANDED))


def _step(
    state: np.ndarray,
    working: np.ndarray,
    direction: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Take one balanced step and retain the unsettled indices in order.

    Args:
        state: Inclusion probabilities, updated in place.
        working: Active indices. Survivors move to the front of this array.
        direction: Unit vector along which the constraints stay fixed.
        rng: Random generator for choosing the direction of the step.

    Returns:
        Number of survivors, or -1 if no finite step is possible.
    """
    forward, backward = np.inf, np.inf
    for j, idx in enumerate(working):
        d, x = direction[j], state[idx]
        if d > 0:
            forward = min(forward, (1 - x) / d)
            backward = min(backward, x / d)
        elif d < 0:
            forward = min(forward, x / -d)
            backward = min(backward, (1 - x) / -d)
    if forward + backward <= 0 or not np.isfinite(forward + backward):
        return -1
    signed = forward if rng.random() < backward / (forward + backward) else -backward
    # NumPy multiplies a Python scalar at the precision of the direction.
    signed = direction.dtype.type(signed)
    keep = 0
    for j, idx in enumerate(working):
        x = state[idx] + signed * direction[j]
        if x <= LANDED:
            x = 0.0
        elif x >= 1 - LANDED:
            x = 1.0
        else:
            working[keep] = idx
            keep += 1
        state[idx] = x
    return keep


def _flight_phase(
    state: np.ndarray, constraints: np.ndarray, rng: np.random.Generator
) -> None:
    """Run the balanced walk until too few coordinates remain.

    Chauvet and Tille (2006) use one more coordinate than there are
    constraints, so each step needs only a small singular value decomposition.

    Args:
        state: Inclusion probabilities, updated in place.
        constraints: Rows whose weighted totals the walk preserves.
        rng: Source of randomness.
    """
    width = constraints.shape[0] + 1
    pool = _unsettled(state)
    if pool.size < width:
        return
    working = pool[:width]
    # Refill from the end, as in the original stack. Changing the order
    # changes which items can land together, even with the same marginals.
    last = pool.size
    for _ in range(state.size + width):
        block = constraints[:, working]
        _, _, right = np.linalg.svd(block)
        direction = right[-1]
        if np.linalg.norm(block @ direction) > 1e-8 * max(1.0, np.abs(block).max()):
            return
        keep = _step(state, working, direction, rng)
        if keep < 0:
            return
        for j in range(keep, width):
            if last == width:
                return
            last -= 1
            working[j] = pool[last]


def _systematic_pps(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Select with exact probabilities ``pi`` and a count of ``round(sum(pi))``.

    Systematic pi-ps (Madow 1949): lay the probabilities end to end, then take
    every point one unit apart from a uniform random start. An item is selected
    when a point lands in its interval, which happens with probability equal to
    its length, and the number of points landing in a run of total length ``S``
    is ``S`` when ``S`` is an integer -- so the marginals and the total both come
    out right. The order is randomized so the result does not depend on how the
    caller happened to arrange the items.

    Args:
        pi: Probabilities, each in ``[0, 1]``.
        rng: Source of randomness.

    Returns:
        np.ndarray: Zeros and ones, one per input probability.
    """
    order = rng.permutation(pi.size)
    cumulative = np.cumsum(pi[order])
    preceding = np.concatenate(([0.0], cumulative[:-1]))

    start = rng.random()
    hit = np.floor(cumulative - start) > np.floor(preceding - start)

    selected = np.zeros(pi.size)
    selected[order[hit]] = 1.0
    return selected


def cube_sample(
    pi: np.ndarray, constraints: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Draw a balanced sample whose inclusion probabilities are exactly ``pi``.

    Args:
        pi: Target inclusion probabilities. Must sum to an integer for the sample
            size to be fixed; see :func:`scale_pi_to_budget`.
        constraints: Balancing rows, most dispensable first. The walk preserves
            ``constraints @ state`` exactly for as long as it can, and drops rows
            from the top when it stalls, so the **last** row is the one that
            survives to the end and should be the sample-size constraint.
        rng: Source of randomness.

    Returns:
        np.ndarray: Boolean mask of the selected items.

    Raises:
        ValueError: If ``constraints`` has a column for every item is violated,
            that is, if its width does not match ``pi``.
    """
    if constraints.shape[1] != pi.size:
        raise ValueError(
            f"constraints has {constraints.shape[1]} columns but pi has {pi.size} items"
        )

    state = np.clip(np.asarray(pi, dtype=float).copy(), 0.0, 1.0)
    for first_row in range(constraints.shape[0]):
        _flight_phase(state, constraints[first_row:], rng)
        if _unsettled(state).size == 0:
            break

    # Normally nothing is left: the sample-size row survives to the end, so once
    # every other coordinate has landed the last one is forced to an integer.
    # Two things can still leave a straggler -- probabilities that did not sum to
    # an integer, so no fixed-size design existed at all, and accumulated
    # floating-point drift in the preserved rows over many steps.
    #
    # Settling them independently would handle the first case but not the second,
    # because drift of a few ulps would then cost or gain a whole item at random.
    # Systematic pi-ps settles them jointly: it keeps each marginal exactly, and
    # its count is the total rounded rather than a coin flip per coordinate.
    stragglers = _unsettled(state)
    if stragglers.size:
        state[stragglers] = _systematic_pps(state[stragglers], rng)
    return state > 0.5
