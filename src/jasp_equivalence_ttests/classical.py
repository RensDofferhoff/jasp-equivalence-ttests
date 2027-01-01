"""Classical TOST Equivalence T-Tests (`Independent`, `Paired`, `OneSample`)."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel
from scipy import stats

import jasp
from jasp_stats import noncentral_t_ci_for_d, safe_mean_and_std, t_ci

from ._common import (
    BoundsType,
    ClassicalTestType,
    EquivalenceIndependentOptions,
    EquivalenceOneSampleOptions,
    EquivalencePairedOptions,
    GroupSplitSummary,
    OneSampleSummary,
    PairedSummary,
    check_and_summarize_independent,
    check_and_summarize_one_sample,
    check_and_summarize_paired,
    format_bound,
    ordered_levels,
    resolve_classical_bounds,
    safe_slug,
)
from .plots import equivalence_bounds_plot


class ClassicalTOSTResult(BaseModel):
    t_test: float
    df_test: float
    p_test: float
    t_upper: float
    df_upper: float
    p_upper: float
    t_lower: float
    df_lower: float
    p_lower: float
    low_cohen: float
    high_cohen: float
    est_cohen: float
    ci_low_cohen: float | None
    ci_high_cohen: float | None
    low_raw: float
    high_raw: float
    est_raw: float
    ci_low_raw: float | None
    ci_high_raw: float | None
    sd_ref: float


def _goulet_smd_ci(
    diff: float,
    denom_sd: float,
    d_df: float,
    mult_lamb: float,
    alpha: float,
    zero_scale: float,
) -> tuple[float, float | None, float | None]:
    """Compute bias-corrected Hedges' g and Goulet-Pelletier & Cousineau (2018) CI
    matching `TOSTER::t_TOST(..., bias_correction = TRUE, smd_ci = "goulet")`."""
    if d_df > 1.0:
        j_corr = math.exp(
            math.lgamma(d_df / 2.0)
            - math.log(math.sqrt(d_df / 2.0))
            - math.lgamma((d_df - 1.0) / 2.0)
        )
    else:
        j_corr = 1.0
    d_abs = abs(diff) / denom_sd * j_corr
    d_lambda = d_abs * mult_lamb
    if d_df <= 0.0 or not math.isfinite(d_lambda):
        cohend = -d_abs if diff < 0.0 else d_abs
        return float(cohend), None, None

    t_low = float(stats.nct.ppf(alpha, d_df, d_lambda))
    t_high = float(stats.nct.ppf(1.0 - alpha, d_df, d_lambda))
    if diff == 0.0 or d_lambda == 0.0:
        d_low = t_low * zero_scale
        d_high = t_high * zero_scale
    else:
        d_low = (t_low / d_lambda) * d_abs
        d_high = (t_high / d_lambda) * d_abs

    if diff < 0.0:
        cohend = -d_abs
        d_low, d_high = -d_high, -d_low
    else:
        cohend = d_abs

    ci_lo = float(d_low) if math.isfinite(d_low) else None
    ci_hi = float(d_high) if math.isfinite(d_high) else None
    return float(cohend), ci_lo, ci_hi


def _finish_tost(
    *,
    diff_for_test: float,
    est_raw: float,
    sd_ref: float,
    se_diff: float,
    df: float,
    scale_factor: float,
    low_raw: float,
    high_raw: float,
    low_cohen: float,
    high_cohen: float,
    alpha: float,
    smd_override: tuple[float, float | None, float | None] | None = None,
) -> ClassicalTOSTResult:
    ci_level = 1.0 - 2.0 * alpha
    t0 = diff_for_test / se_diff
    p0 = float(2.0 * stats.t.sf(abs(t0), df))

    if math.isinf(low_raw) and low_raw < 0:
        t_low = float("inf")
        p_low = 0.0
    else:
        t_low = (diff_for_test - low_raw) / se_diff
        p_low = float(stats.t.sf(t_low, df))

    if math.isinf(high_raw) and high_raw > 0:
        t_high = float("-inf")
        p_high = 0.0
    else:
        t_high = (diff_for_test - high_raw) / se_diff
        p_high = float(stats.t.cdf(t_high, df))

    ci_lo_raw, ci_hi_raw = t_ci(est_raw, se_diff, df, ci_level, "two-sided")
    if smd_override is not None:
        est_cohen, ci_lo_d, ci_hi_d = smd_override
    else:
        est_cohen = t0 * scale_factor
        ci_lo_d, ci_hi_d = noncentral_t_ci_for_d(t0, df, scale_factor, ci_level, "two-sided")

    return ClassicalTOSTResult(
        t_test=float(t0),
        df_test=float(df),
        p_test=p0,
        t_upper=float(t_high),
        df_upper=float(df),
        p_upper=p_high,
        t_lower=float(t_low),
        df_lower=float(df),
        p_lower=p_low,
        low_cohen=float(low_cohen),
        high_cohen=float(high_cohen),
        est_cohen=float(est_cohen),
        ci_low_cohen=ci_lo_d,
        ci_high_cohen=ci_hi_d,
        low_raw=float(low_raw),
        high_raw=float(high_raw),
        est_raw=float(est_raw),
        ci_low_raw=ci_lo_raw,
        ci_high_raw=ci_hi_raw,
        sd_ref=float(sd_ref),
    )


@jasp.step(cache="auto")
def compute_tost_independent(
    split: GroupSplitSummary,
    test_type: ClassicalTestType,
    boundstype: BoundsType,
    lower: float,
    upper: float,
    alpha: float,
) -> ClassicalTOSTResult:
    """Compute Student or Welch independent-samples TOST from sufficient stats."""
    n1, n2 = split.n1, split.n2
    s_max = max(abs(split.sd1), abs(split.sd2))
    if not math.isfinite(s_max) or s_max <= 0.0:
        raise ValueError("Cannot compute TOST because variance/SE is 0.")
    u1, u2 = split.sd1 / s_max, split.sd2 / s_max
    if test_type == "welchs":
        sd_ref = s_max * math.sqrt(0.5 * (u1 * u1 + u2 * u2))
        s1n = (u1 * u1) / n1
        s2n = (u2 * u2) / n2
        se_diff = s_max * math.sqrt(s1n + s2n)
        denom = (s1n**2) / (n1 - 1) + (s2n**2) / (n2 - 1)
        if denom <= 0.0 or se_diff <= 0.0 or sd_ref <= 0.0:
            raise ValueError("Cannot compute Welch TOST because variance/SE is 0.")
        df = ((s1n + s2n) ** 2) / denom
        scale_factor = se_diff / sd_ref
    else:
        df = float(n1 + n2 - 2)
        sp2_u = ((n1 - 1) * (u1 * u1) + (n2 - 1) * (u2 * u2)) / df
        sd_ref = s_max * math.sqrt(max(sp2_u, 0.0))
        scale_factor = math.sqrt(1.0 / n1 + 1.0 / n2)
        se_diff = sd_ref * scale_factor
        if se_diff <= 0.0 or sd_ref <= 0.0:
            raise ValueError("Cannot compute Student TOST because pooled SD is 0.")

    if boundstype == "raw":
        low_raw, high_raw = lower, upper
        low_cohen = low_raw / sd_ref if math.isfinite(low_raw) else low_raw
        high_cohen = high_raw / sd_ref if math.isfinite(high_raw) else high_raw
    else:
        low_cohen, high_cohen = lower, upper
        low_raw = low_cohen * sd_ref if math.isfinite(low_cohen) else low_cohen
        high_raw = high_cohen * sd_ref if math.isfinite(high_cohen) else high_cohen

    diff = split.mean1 - split.mean2
    v1_s, v2_s = split.sd1**2, split.sd2**2
    if test_type == "welchs":
        d_df_smd = (
            ((n1 - 1) * (n2 - 1) * (v1_s + v2_s) ** 2)
            / ((n2 - 1) * v1_s**2 + (n1 - 1) * v2_s**2)
        )
        ntilde = (2.0 * n1 * n2) / (n1 + n2)
        mult_lamb = math.sqrt(ntilde / 2.0)
    else:
        d_df_smd = float(n1 + n2 - 2)
        mult_lamb = math.sqrt(
            (n1 * n2 * (v1_s + v2_s)) / (2.0 * (n2 * v1_s + n1 * v2_s))
        )
    zero_scale = (n1 + n2) / (math.sqrt(d_df_smd) * math.sqrt(n1 * n2))
    smd_override = _goulet_smd_ci(diff, sd_ref, d_df_smd, mult_lamb, alpha, zero_scale)
    return _finish_tost(
        diff_for_test=diff,
        est_raw=diff,
        sd_ref=sd_ref,
        se_diff=se_diff,
        df=df,
        scale_factor=scale_factor,
        low_raw=low_raw,
        high_raw=high_raw,
        low_cohen=low_cohen,
        high_cohen=high_cohen,
        alpha=alpha,
        smd_override=smd_override,
    )


@jasp.step(cache="auto")
def compute_tost_paired(
    summary: PairedSummary,
    boundstype: BoundsType,
    lower: float,
    upper: float,
    alpha: float,
) -> ClassicalTOSTResult:
    """Compute paired-samples TOST from sufficient stats."""
    sd_ref = summary.sd_diff
    se_diff = summary.se_diff
    df = float(summary.n - 1)
    scale_factor = 1.0 / math.sqrt(summary.n)
    if boundstype == "raw":
        low_raw, high_raw = lower, upper
        low_cohen = low_raw / sd_ref if math.isfinite(low_raw) else low_raw
        high_cohen = high_raw / sd_ref if math.isfinite(high_raw) else high_raw
    else:
        low_cohen, high_cohen = lower, upper
        low_raw = low_cohen * sd_ref if math.isfinite(low_cohen) else low_cohen
        high_raw = high_cohen * sd_ref if math.isfinite(high_cohen) else high_cohen

    diff = summary.mean_diff
    n_p = summary.n
    d_df_smd = float(2 * n_p - 2)
    r12 = max(-1.0 + 1e-15, min(1.0 - 1e-15, summary.r12))
    mult_lamb = math.sqrt(n_p / (2.0 * max(1.0 - r12, 1e-15)))
    zero_scale = (2.0 * n_p) / (math.sqrt(d_df_smd) * math.sqrt(2.0 * n_p))
    smd_override = _goulet_smd_ci(diff, sd_ref, d_df_smd, mult_lamb, alpha, zero_scale)
    return _finish_tost(
        diff_for_test=diff,
        est_raw=diff,
        sd_ref=sd_ref,
        se_diff=se_diff,
        df=df,
        scale_factor=scale_factor,
        low_raw=low_raw,
        high_raw=high_raw,
        low_cohen=low_cohen,
        high_cohen=high_cohen,
        alpha=alpha,
        smd_override=smd_override,
    )


@jasp.step(cache="auto")
def compute_tost_one_sample(
    summary: OneSampleSummary,
    mu: float,
    boundstype: BoundsType,
    lower: float,
    upper: float,
    alpha: float,
) -> ClassicalTOSTResult:
    """Compute one-sample TOST from sufficient stats.

    Matches Classic JASP (`TOSTER::dataTOSTone` / `test-equivalenceonesamplettest.R`):
    raw bounds are absolute mean values, whereas Cohen's d bounds are distances from `mu`.
    """
    sd_ref = summary.sd
    se_diff = summary.se
    df = float(summary.n - 1)
    scale_factor = 1.0 / math.sqrt(summary.n)
    if boundstype == "raw":
        low_raw, high_raw = lower, upper
        low_cohen = (low_raw - mu) / sd_ref if math.isfinite(low_raw) else low_raw
        high_cohen = (high_raw - mu) / sd_ref if math.isfinite(high_raw) else high_raw
        diff_for_test = summary.mean
        low_for_test = low_raw
        high_for_test = high_raw
    else:
        low_cohen, high_cohen = lower, upper
        low_raw = (mu + low_cohen * sd_ref) if math.isfinite(low_cohen) else low_cohen
        high_raw = (mu + high_cohen * sd_ref) if math.isfinite(high_cohen) else high_cohen
        diff_for_test = summary.mean - mu
        low_for_test = (low_raw - mu) if math.isfinite(low_raw) else low_raw
        high_for_test = (high_raw - mu) if math.isfinite(high_raw) else high_raw

    t0 = (summary.mean - mu) / se_diff
    p0 = float(2.0 * stats.t.sf(abs(t0), df))
    if math.isinf(low_for_test) and low_for_test < 0:
        t_low, p_low = float("inf"), 0.0
    else:
        t_low = (diff_for_test - low_for_test) / se_diff
        p_low = float(stats.t.sf(t_low, df))
    if math.isinf(high_for_test) and high_for_test > 0:
        t_high, p_high = float("-inf"), 0.0
    else:
        t_high = (diff_for_test - high_for_test) / se_diff
        p_high = float(stats.t.cdf(t_high, df))

    ci_level = 1.0 - 2.0 * alpha
    ci_lo_raw, ci_hi_raw = t_ci(summary.mean, se_diff, df, ci_level, "two-sided")
    zero_scale = (2.0 * summary.n) / (math.sqrt(df) * math.sqrt(2.0 * summary.n))
    est_cohen, ci_lo_d, ci_hi_d = _goulet_smd_ci(
        summary.mean - mu, sd_ref, df, math.sqrt(summary.n), alpha, zero_scale
    )

    return ClassicalTOSTResult(
        t_test=float(t0),
        df_test=float(df),
        p_test=p0,
        t_upper=float(t_high),
        df_upper=float(df),
        p_upper=p_high,
        t_lower=float(t_low),
        df_lower=float(df),
        p_lower=p_low,
        low_cohen=float(low_cohen),
        high_cohen=float(high_cohen),
        est_cohen=float(est_cohen),
        ci_low_cohen=ci_lo_d,
        ci_high_cohen=ci_hi_d,
        low_raw=float(low_raw),
        high_raw=float(high_raw),
        est_raw=float(summary.mean),
        ci_low_raw=ci_lo_raw,
        ci_high_raw=ci_hi_raw,
        sd_ref=float(sd_ref),
    )


def _bounds_ci_overtitle(alpha: float) -> str:
    pct = 100.0 * (1.0 - 2.0 * alpha)
    return f"{int(round(pct))}% Confidence Interval" if abs(pct - round(pct)) < 1e-9 else f"{pct:g}% Confidence Interval"


def _tost_main_cols(*, paired: bool = False) -> list[jasp.TableColumn]:
    if paired:
        return [
            jasp.TableColumn(key="variable1", label="", type="string"),
            jasp.TableColumn(key="separator", label="", type="string"),
            jasp.TableColumn(key="variable2", label="", type="string"),
            jasp.TableColumn(key="statistic", label="Statistic", type="string"),
            jasp.TableColumn(key="t", label="t", type="number"),
            jasp.TableColumn(key="df", label="df", type="number"),
            jasp.TableColumn(key="p", label="p", type="pvalue"),
        ]
    return [
        jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
        jasp.TableColumn(key="statistic", label="Statistic", type="string"),
        jasp.TableColumn(key="t", label="t", type="number"),
        jasp.TableColumn(key="df", label="df", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]


def _tost_bounds_cols(alpha: float, *, paired: bool = False) -> list[jasp.TableColumn]:
    ot = _bounds_ci_overtitle(alpha)
    if paired:
        return [
            jasp.TableColumn(key="variable1", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="separator", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="variable2", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="statistic", label="Statistic", type="string"),
            jasp.TableColumn(key="low", label="Low", type="number"),
            jasp.TableColumn(key="high", label="High", type="number"),
            jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ot),
            jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ot),
        ]
    return [
        jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
        jasp.TableColumn(key="statistic", label="Bounds type", type="string"),
        jasp.TableColumn(key="low", label="Low", type="number"),
        jasp.TableColumn(key="high", label="High", type="number"),
        jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ot),
        jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ot),
    ]


def _region_footnote(low: float, high: float, boundstype: BoundsType, mu: float | None = None) -> str:
    scale_txt = "raw" if boundstype == "raw" else "Cohen's d"
    if mu is not None and boundstype == "raw":
        return f"Equivalence region spans [{format_bound(low)}, {format_bound(high)}] on the {scale_txt} scale (test value = {mu:g})."
    return f"Equivalence region spans [{format_bound(low)}, {format_bound(high)}] on the {scale_txt} scale."


@jasp.analysis("EquivalenceIndependentSamplesTTest")
def equivalence_independent(data: jasp.Dataset, opts: EquivalenceIndependentOptions) -> jasp.Report:
    """Classical Equivalence Independent Samples T-Test (Student & Welch TOST)."""
    report = jasp.Report()
    main_cols = _tost_main_cols(paired=False)
    bounds_cols = _tost_bounds_cols(opts.alpha, paired=False)

    if not opts.variables or not opts.groupingVariable:
        report.table("equivalence_ind_main", "Equivalence Independent Samples T-Test", columns=main_cols, rows=[])
        report.table("equivalence_ind_bounds", "Equivalence Bounds", columns=bounds_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and a grouping variable with 2 levels to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    low, high = resolve_classical_bounds(
        opts.equivalenceRegion, opts.lowerbound, opts.upperbound, opts.lower_max, opts.upper_min
    )
    disp_group = data.display_name(opts.groupingVariable)
    levels = ordered_levels(data.select([opts.groupingVariable]).to_polars(), opts.groupingVariable)
    if len(levels) != 2:
        raise ValueError(
            f"Grouping variable '{disp_group}' must have exactly 2 levels (found {len(levels)}: {levels})."
        )
    level1, level2 = levels

    col_display_map = {v: data.display_name(v) for v in opts.variables}
    use_listwise = opts.missingValues == "excludeListwise" and len(opts.variables) > 1
    listwise_vars = sorted(set(opts.variables)) if use_listwise else None
    full_sub = data.select([*opts.variables, opts.groupingVariable]) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_fns: list[jasp.Footnote] = []
    bounds_rows: list[dict[str, Any]] = []
    bounds_fns: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    desc_fns: list[jasp.Footnote] = []
    plot_items: list[tuple[str, str, ClassicalTOSTResult]] = []

    for idx, var in enumerate(opts.variables):
        disp_var = col_display_map[var]
        v_sub = full_sub if full_sub is not None else data.select([var, opts.groupingVariable])
        split, err = check_and_summarize_independent(
            v_sub,
            var,
            disp_var,
            opts.groupingVariable,
            disp_group,
            level1,
            level2,
            listwise_vars,
            col_display_map=col_display_map,
        )
        if err is not None or split is None:
            msg = err or f"Unable to compute TOST for '{disp_var}'."
            r_main = len(main_rows)
            main_rows.append({"variable": disp_var, "statistic": float("nan"), "t": None, "df": None, "p": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_main, col="statistic")))
            r_b = len(bounds_rows)
            bounds_rows.append({"variable": disp_var, "statistic": float("nan"), "low": None, "high": None, "lower": None, "upper": None})
            bounds_fns.append(jasp.Footnote(id=safe_slug("fn_err_b", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_b, col="statistic")))
            if opts.descriptives:
                r_d = len(desc_rows)
                desc_rows.append({"variable": disp_var, "level": float("nan"), "N": None, "mean": None, "sd": None, "se": None})
                desc_fns.append(jasp.Footnote(id=safe_slug("fn_err_d", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_d, col="level")))
            continue

        try:
            res = compute_tost_independent(split, opts.tests, opts.boundstype, low, high, opts.alpha)
        except ValueError as exc:
            msg = str(exc)
            r_main = len(main_rows)
            main_rows.append({"variable": disp_var, "statistic": float("nan"), "t": None, "df": None, "p": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_main, col="statistic")))
            r_b = len(bounds_rows)
            bounds_rows.append({"variable": disp_var, "statistic": float("nan"), "low": None, "high": None, "lower": None, "upper": None})
            bounds_fns.append(jasp.Footnote(id=safe_slug("fn_err_b", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_b, col="statistic")))
            continue

        main_rows.extend(
            [
                {"variable": disp_var, "statistic": "T-Test", "t": res.t_test, "df": res.df_test, "p": res.p_test},
                {"variable": disp_var, "statistic": "Upper bound", "t": res.t_upper, "df": res.df_upper, "p": res.p_upper},
                {"variable": disp_var, "statistic": "Lower bound", "t": res.t_lower, "df": res.df_lower, "p": res.p_lower},
            ]
        )
        bounds_rows.extend(
            [
                {"variable": disp_var, "statistic": "Cohen's d", "low": res.low_cohen, "high": res.high_cohen, "lower": res.ci_low_cohen, "upper": res.ci_high_cohen},
                {"variable": disp_var, "statistic": "Raw", "low": res.low_raw, "high": res.high_raw, "lower": res.ci_low_raw, "upper": res.ci_high_raw},
            ]
        )
        if opts.descriptives:
            desc_rows.extend(
                [
                    {"variable": disp_var, "level": split.level1, "N": split.n1, "mean": split.mean1, "sd": split.sd1, "se": split.se1},
                    {"variable": disp_var, "level": split.level2, "N": split.n2, "mean": split.mean2, "sd": split.sd2, "se": split.se2},
                ]
            )
        plot_items.append((var, disp_var, res))

    test_lbl = "Welch" if opts.tests == "welchs" else "Student"
    main_fns.append(jasp.Footnote(id="fn_test_type", text=f"{test_lbl} t-test. Group contrast: {level1} - {level2}."))
    main_fns.append(jasp.Footnote(id="fn_region", text=_region_footnote(low, high, opts.boundstype)))
    bounds_fns.append(
        jasp.Footnote(
            id="fn_d_ci",
            text="Cohen's d confidence interval computed via exact noncentral-t inversion.",
        )
    )

    report.table("equivalence_ind_main", "Equivalence Independent Samples T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)
    report.table("equivalence_ind_bounds", "Equivalence Bounds", columns=bounds_cols, rows=bounds_rows, footnotes=bounds_fns)

    if opts.descriptives:
        report.table(
            "equivalence_ind_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="level", label="Group", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
            ],
            rows=desc_rows,
            footnotes=desc_fns,
        )

    if opts.equivalenceboundsplot:
        ci_level = 1.0 - 2.0 * opts.alpha
        for idx, (var, disp_var, res) in enumerate(plot_items):
            if opts.boundstype == "raw":
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_raw, res.low_raw, res.high_raw, res.ci_low_raw, res.ci_high_raw
                y_lbl = f"{disp_var} (Raw difference)"
            else:
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_cohen, res.low_cohen, res.high_cohen, res.ci_low_cohen, res.ci_high_cohen
                y_lbl = f"{disp_var} (Cohen's d)"
            if ci_lo is None or ci_hi is None:
                continue
            chart = equivalence_bounds_plot(
                estimate=est,
                ci_lower=ci_lo,
                ci_upper=ci_hi,
                low_bound=lo_b,
                high_bound=hi_b,
                ci_level=ci_level,
                y_label=y_lbl,
                reference_value=0.0,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
            report.plot(
                safe_slug("plots/bounds", str(idx), var),
                f"Equivalence Bounds Plot — {disp_var}",
                chart,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    return report


@jasp.analysis("EquivalencePairedSamplesTTest")
def equivalence_paired(data: jasp.Dataset, opts: EquivalencePairedOptions) -> jasp.Report:
    """Classical Equivalence Paired Samples T-Test (TOST)."""
    report = jasp.Report()
    main_cols = _tost_main_cols(paired=True)
    bounds_cols = _tost_bounds_cols(opts.alpha, paired=True)

    valid_pairs = [(a, b) for a, b in opts.pairs if a and b]
    if not valid_pairs:
        report.table("equivalence_paired_main", "Equivalence Paired Samples T-Test", columns=main_cols, rows=[])
        report.table("equivalence_paired_bounds", "Equivalence Bounds", columns=bounds_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable pair to run the analysis.",
            level="info",
            title="Waiting for variable pairs",
        )
        return report

    low, high = resolve_classical_bounds(
        opts.equivalenceRegion, opts.lowerbound, opts.upperbound, opts.lower_max, opts.upper_min
    )
    all_vars = list(dict.fromkeys(v for pair in valid_pairs for v in pair))
    col_display_map = {v: data.display_name(v) for v in all_vars}
    use_listwise = opts.missingValues == "excludeListwise" and len(all_vars) > 2
    listwise_vars = sorted(all_vars) if use_listwise else None
    full_sub = data.select(all_vars) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_fns: list[jasp.Footnote] = []
    bounds_rows: list[dict[str, Any]] = []
    bounds_fns: list[jasp.Footnote] = []
    plot_items: list[tuple[int, str, str, str, ClassicalTOSTResult]] = []

    for idx, (v1, v2) in enumerate(valid_pairs):
        d1, d2 = col_display_map[v1], col_display_map[v2]
        pair_label = f"{d1} - {d2}"
        p_sub = full_sub if full_sub is not None else data.select(list(dict.fromkeys([v1, v2])))
        summary, err = check_and_summarize_paired(
            p_sub, v1, v2, d1, d2, listwise_vars, col_display_map=col_display_map
        )
        if err is not None or summary is None:
            msg = err or f"Unable to compute TOST for '{pair_label}'."
            r_main = len(main_rows)
            main_rows.append({"variable1": d1, "separator": "-", "variable2": d2, "statistic": float("nan"), "t": None, "df": None, "p": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), v1, v2), text=msg, target=jasp.FootnoteTarget(row=r_main, col="statistic")))
            r_b = len(bounds_rows)
            bounds_rows.append({"variable1": d1, "separator": "-", "variable2": d2, "statistic": float("nan"), "low": None, "high": None, "lower": None, "upper": None})
            bounds_fns.append(jasp.Footnote(id=safe_slug("fn_err_b", str(idx), v1, v2), text=msg, target=jasp.FootnoteTarget(row=r_b, col="statistic")))
            continue

        res = compute_tost_paired(summary, opts.boundstype, low, high, opts.alpha)
        main_rows.extend(
            [
                {"variable1": d1, "separator": "-", "variable2": d2, "statistic": "T-Test", "t": res.t_test, "df": res.df_test, "p": res.p_test},
                {"variable1": "", "separator": "", "variable2": "", "statistic": "Upper bound", "t": res.t_upper, "df": res.df_upper, "p": res.p_upper},
                {"variable1": "", "separator": "", "variable2": "", "statistic": "Lower bound", "t": res.t_lower, "df": res.df_lower, "p": res.p_lower},
            ]
        )
        bounds_rows.extend(
            [
                {"variable1": d1, "separator": "-", "variable2": d2, "statistic": "Cohen's d", "low": res.low_cohen, "high": res.high_cohen, "lower": res.ci_low_cohen, "upper": res.ci_high_cohen},
                {"variable1": d1, "separator": "-", "variable2": d2, "statistic": "Raw", "low": res.low_raw, "high": res.high_raw, "lower": res.ci_low_raw, "upper": res.ci_high_raw},
            ]
        )
        plot_items.append((idx, v1, v2, pair_label, res))

    main_fns.append(jasp.Footnote(id="fn_region", text=_region_footnote(low, high, opts.boundstype)))
    bounds_fns.append(
        jasp.Footnote(
            id="fn_d_ci",
            text="Cohen's d confidence interval computed via exact noncentral-t inversion.",
        )
    )
    report.table("equivalence_paired_main", "Equivalence Paired Samples T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)
    report.table("equivalence_paired_bounds", "Equivalence Bounds", columns=bounds_cols, rows=bounds_rows, footnotes=bounds_fns)

    if opts.descriptives:
        from ._common import extract_one_sample

        desc_rows: list[dict[str, Any]] = []
        for var in all_vars:
            vals = extract_one_sample(
                full_sub if full_sub is not None else data.select([var]),
                var,
                listwise_vars if use_listwise else None,
            )
            n = len(vals)
            mean, sd = safe_mean_and_std(vals, ddof=1)
            se = sd / math.sqrt(n) if (n >= 2 and math.isfinite(sd)) else float("nan")
            desc_rows.append({"level": col_display_map[var], "N": n, "mean": mean, "sd": sd, "se": se})
        report.table(
            "equivalence_paired_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="level", label="", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
            ],
            rows=desc_rows,
        )

    if opts.equivalenceboundsplot:
        ci_level = 1.0 - 2.0 * opts.alpha
        for idx, v1, v2, pair_label, res in plot_items:
            if opts.boundstype == "raw":
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_raw, res.low_raw, res.high_raw, res.ci_low_raw, res.ci_high_raw
                y_lbl = f"{pair_label} (Raw difference)"
            else:
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_cohen, res.low_cohen, res.high_cohen, res.ci_low_cohen, res.ci_high_cohen
                y_lbl = f"{pair_label} (Cohen's d)"
            if ci_lo is None or ci_hi is None:
                continue
            chart = equivalence_bounds_plot(
                estimate=est,
                ci_lower=ci_lo,
                ci_upper=ci_hi,
                low_bound=lo_b,
                high_bound=hi_b,
                ci_level=ci_level,
                y_label=y_lbl,
                reference_value=0.0,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
            report.plot(
                safe_slug("plots/bounds", str(idx), v1, v2),
                f"Equivalence Bounds Plot — {pair_label}",
                chart,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    return report


@jasp.analysis("EquivalenceOneSampleTTest")
def equivalence_one_sample(data: jasp.Dataset, opts: EquivalenceOneSampleOptions) -> jasp.Report:
    """Classical Equivalence One Sample T-Test (TOST)."""
    report = jasp.Report()
    main_cols = _tost_main_cols(paired=False)
    bounds_cols = _tost_bounds_cols(opts.alpha, paired=False)

    if not opts.variables:
        report.table("equivalence_one_main", "Equivalence One Sample T-Test", columns=main_cols, rows=[])
        report.table("equivalence_one_bounds", "Equivalence Bounds", columns=bounds_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    low, high = resolve_classical_bounds(
        opts.equivalenceRegion, opts.lowerbound, opts.upperbound, opts.lower_max, opts.upper_min
    )
    col_display_map = {v: data.display_name(v) for v in opts.variables}
    use_listwise = opts.missingValues == "excludeListwise" and len(opts.variables) > 1
    listwise_vars = sorted(set(opts.variables)) if use_listwise else None
    full_sub = data.select(opts.variables) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_fns: list[jasp.Footnote] = []
    bounds_rows: list[dict[str, Any]] = []
    bounds_fns: list[jasp.Footnote] = []
    desc_rows: list[dict[str, Any]] = []
    desc_fns: list[jasp.Footnote] = []
    plot_items: list[tuple[int, str, str, ClassicalTOSTResult]] = []

    for idx, var in enumerate(opts.variables):
        disp_var = col_display_map[var]
        v_sub = full_sub if full_sub is not None else data.select([var])
        summary, err = check_and_summarize_one_sample(
            v_sub, var, disp_var, listwise_vars, col_display_map=col_display_map
        )
        if err is not None or summary is None:
            msg = err or f"Unable to compute TOST for '{disp_var}'."
            r_main = len(main_rows)
            main_rows.append({"variable": disp_var, "statistic": float("nan"), "t": None, "df": None, "p": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_main, col="statistic")))
            r_b = len(bounds_rows)
            bounds_rows.append({"variable": disp_var, "statistic": float("nan"), "low": None, "high": None, "lower": None, "upper": None})
            bounds_fns.append(jasp.Footnote(id=safe_slug("fn_err_b", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_b, col="statistic")))
            if opts.descriptives:
                r_d = len(desc_rows)
                desc_rows.append({"variable": disp_var, "N": float("nan"), "mean": None, "sd": None, "se": None})
                desc_fns.append(jasp.Footnote(id=safe_slug("fn_err_d", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_d, col="N")))
            continue

        res = compute_tost_one_sample(summary, opts.mu, opts.boundstype, low, high, opts.alpha)
        main_rows.extend(
            [
                {"variable": disp_var, "statistic": "T-Test", "t": res.t_test, "df": res.df_test, "p": res.p_test},
                {"variable": disp_var, "statistic": "Upper bound", "t": res.t_upper, "df": res.df_upper, "p": res.p_upper},
                {"variable": disp_var, "statistic": "Lower bound", "t": res.t_lower, "df": res.df_lower, "p": res.p_lower},
            ]
        )
        bounds_rows.extend(
            [
                {"variable": disp_var, "statistic": "Cohen's d", "low": res.low_cohen, "high": res.high_cohen, "lower": res.ci_low_cohen, "upper": res.ci_high_cohen},
                {"variable": disp_var, "statistic": "Raw", "low": res.low_raw, "high": res.high_raw, "lower": res.ci_low_raw, "upper": res.ci_high_raw},
            ]
        )
        if opts.descriptives:
            desc_rows.append({"variable": disp_var, "N": summary.n, "mean": summary.mean, "sd": summary.sd, "se": summary.se})
        plot_items.append((idx, var, disp_var, res))

    main_fns.append(jasp.Footnote(id="fn_mu", text=f"For the Student t-test, the alternative hypothesis specifies that the mean is different from {opts.mu:g}."))
    main_fns.append(jasp.Footnote(id="fn_region", text=_region_footnote(low, high, opts.boundstype, mu=opts.mu)))
    bounds_fns.append(
        jasp.Footnote(
            id="fn_d_ci",
            text="Cohen's d confidence interval computed via exact noncentral-t inversion.",
        )
    )

    report.table("equivalence_one_main", "Equivalence One Sample T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)
    report.table("equivalence_one_bounds", "Equivalence Bounds", columns=bounds_cols, rows=bounds_rows, footnotes=bounds_fns)

    if opts.descriptives:
        report.table(
            "equivalence_one_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
            ],
            rows=desc_rows,
            footnotes=desc_fns,
        )

    if opts.equivalenceboundsplot:
        ci_level = 1.0 - 2.0 * opts.alpha
        for idx, var, disp_var, res in plot_items:
            if opts.boundstype == "raw":
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_raw, res.low_raw, res.high_raw, res.ci_low_raw, res.ci_high_raw
                y_lbl = f"{disp_var} (Raw mean)"
                ref_val = opts.mu
            else:
                est, lo_b, hi_b, ci_lo, ci_hi = res.est_cohen, res.low_cohen, res.high_cohen, res.ci_low_cohen, res.ci_high_cohen
                y_lbl = f"{disp_var} (Cohen's d)"
                ref_val = 0.0
            if ci_lo is None or ci_hi is None:
                continue
            chart = equivalence_bounds_plot(
                estimate=est,
                ci_lower=ci_lo,
                ci_upper=ci_hi,
                low_bound=lo_b,
                high_bound=hi_b,
                ci_level=ci_level,
                y_label=y_lbl,
                reference_value=ref_val,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )
            report.plot(
                safe_slug("plots/bounds", str(idx), var),
                f"Equivalence Bounds Plot — {disp_var}",
                chart,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    return report
