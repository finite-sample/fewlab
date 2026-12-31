"""Generate every table, figure, and inline number the manuscript uses.

Nothing computed reaches the page by hand. Tables are written as booktabs
fragments the document `\\input`s, the figure is written as a PDF, and every
number quoted in prose is emitted as a `\\newcommand` so a sentence and a table
cannot drift apart. Re-running this script after any change to the data or the
estimator updates all three at once.

    uv run --group docs benchmarks/make_exhibits.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_yg_benchmark import MEASURES, frontier, load, run, truth
from style import DESIGN_ORDER, DESIGN_STYLE
from synthetic import (
    bootstrap_comparison,
    covariate_experiment,
    loss_divergence,
    variance_comparison,
)

import fewlab

BUDGETS = [100, 250, 500, 1000, 2000]
SHOWN_BUDGETS = [250, 1000, 2000]
FRONTIER_BUDGETS = [250, 1000, 4000]
CUBE_REPS = 500


def fmt(value: float, digits: int = 3) -> str:
    """Format a number to a fixed count of significant digits.

    Args:
        value: The number.
        digits: Significant digits to keep.

    Returns:
        A string with thousands separators for large integers.
    """
    if value >= 1000 and float(value).is_integer():
        return f"{int(value):,}"
    return f"{float(f'%.{digits}g' % value):g}"


def diagnostics(
    study: fewlab.Study, labels: pd.DataFrame, B: np.ndarray, budget: int, reps: int
) -> dict:
    """Measure why intervals from a poor design fail to cover.

    Under independent draws the Poisson variance estimator is unbiased, so a coverage
    shortfall has to come from somewhere else. This computes the two candidates:
    the skewness of the estimator, which breaks the normal approximation, and
    the relative dispersion of the variance estimate itself, which makes any one
    interval unreliable even when the estimator averages correctly.

    Args:
        study: The study.
        labels: True labels.
        B: The finite-population truth.
        budget: Labeling budget.
        reps: Replicates.

    Returns:
        Per-design skew, variance-estimator ratio and dispersion, and the
        conservatism of the Poisson variance under a fixed-size draw.
    """
    out = {}
    for name in ("pps", "srs"):
        design = study.design(budget, method=name)
        rng = np.random.default_rng(99)
        est, var = [], []
        for _ in range(reps):
            s = study.draw(design, random_state=rng, fixed_size=False)
            if len(s) == 0:
                continue
            e = fewlab.estimate(study.influence, s, labels.loc[s.items])
            est.append(e.coefficients.to_numpy().ravel())
            var.append(e.design_se.to_numpy().ravel() ** 2)
        est, var = np.array(est), np.array(var)
        out[name] = {
            "skew": float(np.abs(pd.DataFrame(est).skew()).max()),
            "var_ratio": float(np.median(var.mean(0) / est.var(0))),
            "var_dispersion": float(np.median(var.std(0) / var.mean(0))),
        }

    design = study.design(budget)
    rng = np.random.default_rng(101)
    vals, ses = [], []
    # Cube draws cost about a second each at this scale, so this is the
    # expensive part. It still needs enough replicates that a ratio of standard
    # deviations is estimable: at 75 draws its own sampling error is about eight
    # percent, which is larger than the effect being measured.
    for _ in range(CUBE_REPS):
        s = study.draw(design, random_state=rng, fixed_size=True)
        # Measure the Poisson approximation under dependence, even though
        # the default on cube samples is the balanced residual estimator.
        e = fewlab.estimate(study.influence, s, labels.loc[s.items], variance="poisson")
        vals.append(e.coefficients.to_numpy().ravel())
        ses.append(e.design_se.to_numpy().ravel())
    vals, ses = np.array(vals), np.array(ses)
    # Pool across coefficients rather than reporting the extremes of 26 separate
    # noisy ratios, whose min and max are dominated by estimation error.
    pooled = float(np.sqrt(np.mean(ses**2) / np.mean(vals.var(axis=0))))
    per_coef = np.asarray(ses).mean(0) / np.asarray(vals).std(0)
    covered = np.abs(vals - B.ravel()) <= 1.96 * ses
    out["cube"] = {
        "se_ratio": pooled,
        "se_ratio_median": float(np.median(per_coef)),
        "coverage": float(covered.mean()),
        "reps": CUBE_REPS,
    }
    return out


def write_evidence_table(table: pd.DataFrame, path: Path) -> None:
    """Write the design comparison as a booktabs tabular.

    Args:
        table: Benchmark results.
        path: Output file.
    """
    shown = table.set_index(["budget", "design"]).loc[
        pd.MultiIndex.from_product([SHOWN_BUDGETS, DESIGN_ORDER])
    ]
    columns = {
        "budget": "$K$",
        "design": "Design",
        "rmse": "RMSE",
        "rmse_vs_srs": "RMSE/SRS",
        "bias_norm": "Bias",
        "coverage": "Coverage",
        "certainty_core": "Core",
    }
    shown = shown.reset_index(names=["budget", "design"])
    styler = (
        shown[list(columns)]
        .rename(columns=columns)
        .style.format(
            {
                "$K$": "{:,}",
                "Design": lambda name: DESIGN_STYLE[name]["label"],
                "RMSE": fmt,
                "RMSE/SRS": "{:.3f}",
                "Bias": lambda value: fmt(value, 2),
                "Coverage": "{:.3f}",
                "Core": "{:,.0f}",
            }
        )
    )
    styler.hide(axis="index").to_latex(path, hrules=True, column_format="rlrrrrr")


def write_frontier_table(curve: pd.DataFrame, path: Path) -> None:
    """Write the shrinkage frontier, marking the smallest RMSE at each budget.

    Args:
        curve: Frontier results.
        path: Output file.
    """
    columns = {
        "budget": "$K$",
        "alpha": r"$\alpha$",
        "bias": "Bias",
        "sd": "SD",
        "rmse": "RMSE",
    }
    smallest = curve.groupby("budget")["rmse"].transform("min")
    styler = (
        curve[list(columns)]
        .rename(columns=columns)
        .style.format(fmt)
        .format({"$K$": "{:,}", r"$\alpha$": "{:.2f}"}, subset=["$K$", r"$\alpha$"])
        .apply(
            lambda rmse: np.where(rmse == smallest, "textbf:--rwrap;", ""),
            subset=["RMSE"],
        )
    )
    styler.hide(axis="index").to_latex(path, hrules=True, column_format="rrrrr")


def write_figure(table: pd.DataFrame, norm: float, path: Path) -> None:
    """Draw accuracy and interval validity against the labeling budget.

    Two panels because there are two questions. The left asks how close the
    estimate gets, against the size of the quantity being estimated. The right
    asks whether the interval around it can be believed.

    Args:
        table: Benchmark results.
        norm: Frobenius norm of the truth, drawn as a reference line.
        path: Output PDF.
    """
    import altair as alt

    styles = [DESIGN_STYLE[name] for name in DESIGN_ORDER]
    labels = [s["label"].replace("$a_j^2$ known", "known norms") for s in styles]
    frame = table.assign(
        method=table.design.map(dict(zip(DESIGN_ORDER, labels, strict=True)))
    )
    legend = alt.Legend(orient="bottom", columns=2, title=None, labelLimit=200)
    base = alt.Chart(frame).encode(
        x=alt.X(
            "budget:Q",
            title="Expected labels",
            scale=alt.Scale(type="log", nice=False, padding=7),
            axis=alt.Axis(values=BUDGETS, format=",d", labelAngle=0),
        ),
        color=alt.Color(
            "method:N",
            scale=alt.Scale(domain=labels, range=[s["color"] for s in styles]),
            legend=legend,
        ),
    )
    points = base.mark_point(filled=True, size=46, opacity=1).encode(
        shape=alt.Shape(
            "method:N",
            scale=alt.Scale(domain=labels, range=[s["marker"] for s in styles]),
            legend=legend,
        )
    )

    def panel(y, reference, title):
        rule = (
            alt.Chart(pd.DataFrame({y.shorthand.split(":")[0]: [reference]}))
            .mark_rule(strokeDash=[4, 3], color="#555")
            .encode(y=y)
        )
        return (rule + base.mark_line().encode(y=y) + points.encode(y=y)).properties(
            width=242, height=185, title=title
        )

    accuracy = panel(
        alt.Y(
            "rmse:Q",
            title="Root mean squared error",
            scale=alt.Scale(type="log", nice=False, padding=7),
            axis=alt.Axis(values=[0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]),
        ),
        norm,
        "Estimation error",
    )
    coverage = panel(
        alt.Y(
            "coverage:Q",
            title="Coverage",
            axis=alt.Axis(format=".0%"),
            scale=alt.Scale(
                domain=[min(0.8, float(table.coverage.min())), 1],
                zero=False,
                nice=False,
            ),
        ),
        0.95,
        "Coverage of 95% intervals",
    )
    (accuracy | coverage).configure_view(stroke=None).configure_axis(
        gridColor="#e8e8e8", titlePadding=8
    ).save(path)


def _write_macros(path: Path, macros: dict) -> None:
    """Write a LaTeX file of newcommand definitions.

    Args:
        path: Output file.
        macros: Name to value.
    """
    path.write_text(
        "% Generated by benchmarks/make_exhibits.py. Do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    )


def write_synthetic(out: Path, covariate_reps: int = 300) -> None:
    """Run the synthetic experiments and write their macros.

    These are separate from the panel macros because they cost seconds rather
    than twenty minutes, and coupling them meant a change to one forced a rerun
    of the other.

    Args:
        out: The generated directory.
        covariate_reps: Replicates for the covariate experiment. The variance
            and bootstrap comparisons keep their own, larger defaults, which the
            manuscript's numbers were generated with.
    """
    macros: dict = {}
    macros.update(covariate_experiment(reps=covariate_reps))
    macros.update(loss_divergence())
    macros.update(variance_comparison())
    macros.update(bootstrap_comparison())
    _write_macros(out / "macros_synthetic.tex", macros)
    print(json.dumps(macros, indent=2))


def main() -> None:
    """Compute everything and write the generated directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("benchmarks/data"))
    ap.add_argument("--out", type=Path, default=Path("ms/generated"))
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument(
        "--redraw",
        action="store_true",
        help="rewrite the tables and figure from results already on disk and stop",
    )
    ap.add_argument(
        "--synthetic-only",
        action="store_true",
        help="rerun only the synthetic experiments, which take seconds",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.redraw:
        redraw(args.out, args.data)
        return
    if args.synthetic_only:
        write_synthetic(args.out, covariate_reps=min(args.reps, 300))
        return

    study, labels = load(args.data)
    B = truth(study, labels)
    stats = json.loads((args.data / "stats.json").read_text())

    rows = []
    for budget in BUDGETS:
        rows.extend(run(study, labels, B, budget, args.reps, seed=20250820 + budget))
    table = pd.DataFrame(rows)
    table["rmse_vs_srs"] = table.groupby("budget")["rmse"].transform(
        lambda s: s / s[table.loc[s.index, "design"] == "srs"].iloc[0]
    )
    curve = frontier(study, labels, B, FRONTIER_BUDGETS, reps=min(args.reps, 200))
    diag = diagnostics(study, labels, B, 250, args.reps * 4)

    table.to_csv(args.out / "benchmark.csv", index=False)
    curve.to_csv(args.out / "frontier.csv", index=False)
    write_evidence_table(table, args.out / "tab_evidence.tex")
    write_frontier_table(curve, args.out / "tab_frontier.tex")

    norm = float(np.linalg.norm(B))
    write_figure(table, norm, args.out / "fig_efficiency.pdf")

    pps = table[table.design == "pps"]
    oracle = table[(table.design == "pps_oracle_norms") & (table.budget == 250)]
    oracle_factor = pps[pps.budget == 250].rmse.iloc[0] / oracle.rmse.iloc[0]
    rmse_two_thousand = pps[pps.budget == 2000].rmse.iloc[0]
    norms = (labels**2).sum(axis=1)
    gain = {
        b: 1
        - curve[curve.budget == b].rmse.min() ** 2
        / curve[(curve.budget == b) & (curve.alpha == 1.0)].rmse.iloc[0] ** 2
        for b in FRONTIER_BUDGETS
    }
    zero = {
        b: curve[(curve.budget == b) & (curve.alpha == 0.0)].bias.iloc[0] / norm
        for b in FRONTIER_BUDGETS
    }

    macros = {
        "PanelUsers": f"{stats['panel_users']:,}",
        "PanelDomains": f"{stats['panel_domains']:,}",
        "PanelVisits": f"{stats['panel_visits']:,}",
        "LabeledDomains": f"{stats['labeled_domains']:,}",
        "LabelCoverage": f"{100 * stats['label_coverage_domains']:.1f}",
        "LabeledVisitShare": f"{100 * stats['labeled_visit_share']:.1f}",
        "EvalUsers": f"{stats['eval_users']:,}",
        "EvalDensity": f"{100 * stats['density']:.2f}",
        "TruthNorm": fmt(norm),
        "NumClasses": str(len(MEASURES)),
        "NumCoefficients": str(B.size),
        "BetaRows": str(B.shape[0]),
        "BetaCols": str(B.shape[1]),
        "EffAtTwoFifty": f"{pps[pps.budget == 250].rmse_vs_srs.iloc[0]:.3f}",
        "EffFactorAtTwoFifty": f"{1 / pps[pps.budget == 250].rmse_vs_srs.iloc[0]:.0f}",
        "EffRatioLo": f"{pps.rmse_vs_srs.min():.3f}",
        "EffRatioHi": f"{pps.rmse_vs_srs.max():.3f}",
        "RmseAtTwoThousand": fmt(rmse_two_thousand),
        "RelErrAtTwoThousand": f"{100 * rmse_two_thousand / norm:.0f}",
        "SrsCoverageLo": f"{table[table.design == 'srs'].coverage.min():.2f}",
        "SrsCoverageHi": f"{table[table.design == 'srs'].coverage.max():.2f}",
        "PpsCoverageLo": f"{pps.coverage.min():.3f}",
        "PpsCoverageHi": f"{pps.coverage.max():.3f}",
        "SrsSkew": f"{diag['srs']['skew']:.1f}",
        "PpsSkew": f"{diag['pps']['skew']:.1f}",
        "SrsVarDispersion": f"{diag['srs']['var_dispersion']:.1f}",
        "PpsVarDispersion": f"{diag['pps']['var_dispersion']:.1f}",
        "SrsVarRatio": f"{diag['srs']['var_ratio']:.2f}",
        "PpsVarRatio": f"{diag['pps']['var_ratio']:.2f}",
        "CubeSeExcess": f"{100 * (diag['cube']['se_ratio'] - 1):.0f}",
        "CubeReps": str(diag["cube"]["reps"]),
        "CubeCoverage": f"{diag['cube']['coverage']:.2f}",
        "NormMedian": fmt(float(norms.median()), 2),
        "NormMax": f"{int(norms.max()):,}",
        "OracleFactor": f"{oracle_factor:.1f}",
        "ShrinkGainSmall": f"{100 * gain[250]:.0f}",
        "ShrinkGainMid": f"{100 * gain[1000]:.0f}",
        "ShrinkGainLarge": f"{100 * gain[4000]:.0f}",
        "ZeroFillBiasLo": f"{100 * min(zero.values()):.0f}",
        "ZeroFillBiasHi": f"{100 * max(zero.values()):.0f}",
        "Reps": str(args.reps),
        "FrontierReps": str(min(args.reps, 200)),
        "HeadlineBudget": "250",
        "BudgetShareAtTwoThousand": f"{100 * 2000 / stats['labeled_domains']:.0f}",
    }

    _write_macros(args.out / "macros.tex", macros)
    write_synthetic(args.out, covariate_reps=min(args.reps, 300))
    print(json.dumps(macros, indent=2))


def redraw(out: Path, data: Path) -> None:
    """Rewrite the tables and figure from results already on disk.

    The Monte Carlo is the expensive part, so a change to an exhibit's look
    should not require re-running the estimation. Reads the CSVs `main` wrote.

    Args:
        out: The generated directory.
        data: Inputs for the complete-label reference line.
    """
    table = pd.read_csv(out / "benchmark.csv")
    write_evidence_table(table, out / "tab_evidence.tex")
    write_frontier_table(pd.read_csv(out / "frontier.csv"), out / "tab_frontier.tex")
    study, labels = load(data)
    norm = float(np.linalg.norm(truth(study, labels)))
    write_figure(table, norm, out / "fig_efficiency.pdf")


if __name__ == "__main__":
    main()
