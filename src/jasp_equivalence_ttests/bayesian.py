"""Bayesian Equivalence T-Tests powered by pure-Rust `jaspbayes_rs.equivalence_ttest_bf`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg
from jasp_stats import safe_mean_and_std

from ._common import (
    Alternative,
    EquivalenceBayesianIndependentOptions,
    EquivalenceBayesianOneSampleOptions,
    EquivalenceBayesianPairedOptions,
    PriorSpec,
    PriorType,
    check_and_summarize_independent,
    check_and_summarize_one_sample,
    check_and_summarize_paired,
    equivalence_bf_header,
    extract_one_sample,
    extract_paired,
    extract_two_groups,
    format_bound,
    format_smd,
    import_jaspbayes,
    normalize_alternative,
    ordered_levels,
    posterior_summary_group_mean,
    resolve_bayesian_bounds,
    resolve_prior_and_bounds_smd,
    safe_slug,
)
from .plots import equivalence_prior_posterior_plot, equivalence_sequential_plot


class BayesEquivalenceResult(BaseModel):
    prior_prob_in: float
    prior_prob_out: float
    post_prob_in: float
    post_prob_out: float
    bf_in_all: float
    bf_out_all: float
    bf_in_out: float
    log_bf_in_out: float
    log_bf10: float
    t_stat: float
    df: float
    n_eff: float
    n1: int
    n2: int | None
    sd_ref: float
    lower_smd: float
    upper_smd: float
    prior_spec: PriorSpec


class PosteriorCurvePayload(BaseModel):
    x: list[float]
    prior_density: list[float]
    posterior_density: list[float]
    median: float
    ci_lower: float
    ci_upper: float


def _prior_density_vec(
    delta: np.ndarray,
    prior_type: PriorType,
    location: float,
    scale: float,
    df: float,
    alternative: Alternative,
) -> np.ndarray:
    sc = max(float(scale), 1e-6)
    if prior_type in ("default", "cauchy"):
        loc = 0.0 if prior_type == "default" else float(location)
        dist = stats.cauchy(loc=loc, scale=sc)
    elif prior_type == "t":
        dist = stats.t(df=max(float(df), 1e-6), loc=float(location), scale=sc)
    else:
        dist = stats.norm(loc=float(location), scale=sc)

    d = np.asarray(dist.pdf(delta), dtype=np.float64)
    if alternative == "greater":
        mass = max(1e-15, 1.0 - float(dist.cdf(0.0)))
        d = np.where(delta < 0.0, 0.0, d / mass)
    elif alternative == "less":
        mass = max(1e-15, float(dist.cdf(0.0)))
        d = np.where(delta > 0.0, 0.0, d / mass)
    return np.where(np.isfinite(d) & (d >= 0.0), d, 0.0)


def _narrow_interval_equivalence_bf(
    jb: Any,
    t_stat: float,
    n1: int,
    n2: int | None,
    eff_lo: float,
    eff_hi: float,
    sd_ref: float,
    lower_smd: float,
    upper_smd: float,
    prior_spec: PriorSpec,
    alternative: Alternative,
) -> BayesEquivalenceResult:
    """Exact midpoint Savage-Dickey limit for microscopic intervals (`width <= 1e-9`)."""
    p_type = "cauchy" if prior_spec.prior_type == "default" else prior_spec.prior_type
    loc = 0.0 if prior_spec.prior_type == "default" else float(prior_spec.location)
    sc = max(float(prior_spec.scale), 1e-12)
    p_df = max(float(prior_spec.df), 1e-12)
    base_alt = jb.informed_ttest_bf(
        float(t_stat),
        int(n1),
        int(n2) if n2 is not None else None,
        prior_type=p_type,
        location=loc,
        scale=sc,
        df=p_df,
        alternative=alternative,
    )
    base_two = (
        base_alt
        if alternative == "twoSided"
        else jb.informed_ttest_bf(
            float(t_stat),
            int(n1),
            int(n2) if n2 is not None else None,
            prior_type=p_type,
            location=loc,
            scale=sc,
            df=p_df,
            alternative="twoSided",
        )
    )
    df_t = float(base_alt["df"])
    n_eff = float(base_alt["n_eff"])
    log_bf10_alt = float(base_alt["log_bf10"])
    log_bf10_two = float(base_two["log_bf10"])

    mid = 0.5 * (eff_lo + eff_hi)
    width = eff_hi - eff_lo
    if p_type == "cauchy":
        dist = stats.cauchy(loc=loc, scale=sc)
    elif p_type == "t":
        dist = stats.t(df=p_df, loc=loc, scale=sc)
    else:
        dist = stats.norm(loc=loc, scale=sc)

    log_pr_mid = float(dist.logpdf(mid))
    if alternative == "greater":
        log_pr_mid -= math.log(max(1e-300, float(dist.sf(0.0))))
    elif alternative == "less":
        log_pr_mid -= math.log(max(1e-300, float(dist.cdf(0.0))))

    log_prior_prob_in = log_pr_mid + math.log(width)
    prior_prob_in = math.exp(log_prior_prob_in) if log_prior_prob_in > -745.0 else 0.0
    prior_prob_in = min(max(prior_prob_in, 0.0), 1.0)
    prior_prob_out = max(0.0, 1.0 - prior_prob_in)
    log_prior_prob_out = math.log1p(-prior_prob_in) if prior_prob_in < 1.0 else -math.inf

    ncp = math.sqrt(n_eff) * mid
    if abs(ncp) <= 1e-15:
        log_lr = 0.0
    else:
        log_lr = float(stats.nct.logpdf(float(t_stat), df=df_t, nc=ncp) - stats.t.logpdf(float(t_stat), df=df_t))
    log_bf_in_all = log_lr - log_bf10_alt
    log_post_prob_in = log_prior_prob_in + log_bf_in_all
    post_prob_in = math.exp(log_post_prob_in) if log_post_prob_in > -745.0 else 0.0
    post_prob_in = min(max(post_prob_in, 0.0), 1.0)
    post_prob_out = max(0.0, 1.0 - post_prob_in)
    log_post_prob_out = math.log1p(-post_prob_in) if post_prob_in < 1.0 else -math.inf

    log_bf_out_all = log_post_prob_out - log_prior_prob_out
    log_bf_in_out = log_bf_in_all - log_bf_out_all

    return BayesEquivalenceResult(
        prior_prob_in=prior_prob_in,
        prior_prob_out=prior_prob_out,
        post_prob_in=post_prob_in,
        post_prob_out=post_prob_out,
        bf_in_all=jbayes.safe_exp(log_bf_in_all),
        bf_out_all=jbayes.safe_exp(log_bf_out_all),
        bf_in_out=jbayes.safe_exp(log_bf_in_out),
        log_bf_in_out=float(log_bf_in_out),
        log_bf10=log_bf10_two,
        t_stat=float(t_stat),
        df=df_t,
        n_eff=n_eff,
        n1=int(n1),
        n2=int(n2) if n2 is not None else None,
        sd_ref=float(sd_ref),
        lower_smd=float(lower_smd),
        upper_smd=float(upper_smd),
        prior_spec=prior_spec,
    )


@jasp.step(cache="auto")
def compute_equivalence_bf_step(
    t_stat: float,
    n1: int,
    n2: int | None,
    lower_smd: float,
    upper_smd: float,
    sd_ref: float,
    prior_spec: PriorSpec,
    alternative: Alternative,
) -> BayesEquivalenceResult:
    """Evaluate exact log-space Bayesian equivalence t-test via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes()
    sup_lo = 0.0 if alternative == "greater" else -math.inf
    sup_hi = 0.0 if alternative == "less" else math.inf
    eff_lo = max(float(lower_smd), sup_lo)
    eff_hi = min(float(upper_smd), sup_hi)
    if math.isfinite(eff_lo) and math.isfinite(eff_hi) and 0.0 < (eff_hi - eff_lo) <= 1e-9:
        return _narrow_interval_equivalence_bf(
            jb,
            float(t_stat),
            int(n1),
            int(n2) if n2 is not None else None,
            eff_lo,
            eff_hi,
            float(sd_ref),
            float(lower_smd),
            float(upper_smd),
            prior_spec,
            alternative,
        )
    res = jb.equivalence_ttest_bf(
        float(t_stat),
        int(n1),
        int(n2) if n2 is not None else None,
        lower=float(lower_smd),
        upper=float(upper_smd),
        prior_type=prior_spec.prior_type,
        location=float(prior_spec.location),
        scale=float(prior_spec.scale),
        df=float(prior_spec.df),
        alternative=alternative,
    )
    return BayesEquivalenceResult(
        prior_prob_in=float(res["prior_prob_in"]),
        prior_prob_out=float(res["prior_prob_out"]),
        post_prob_in=float(res["post_prob_in"]),
        post_prob_out=float(res["post_prob_out"]),
        bf_in_all=float(res["bf_in_all"]),
        bf_out_all=float(res["bf_out_all"]),
        bf_in_out=float(res["bf_in_out"]),
        log_bf_in_out=float(res["log_bf_in_out"]),
        log_bf10=float(res["log_bf10"]),
        t_stat=float(res["t_stat"]),
        df=float(res["df"]),
        n_eff=float(res["n_eff"]),
        n1=int(n1),
        n2=int(n2) if n2 is not None else None,
        sd_ref=float(sd_ref),
        lower_smd=float(lower_smd),
        upper_smd=float(upper_smd),
        prior_spec=prior_spec,
    )


@jasp.step(cache="auto")
def compute_equivalence_posterior_curve_step(
    t_stat: float,
    n1: int,
    n2: int | None,
    prior_type: PriorType,
    location: float,
    scale: float,
    df: float,
    alternative: Alternative,
    ci_level: float = 0.95,
) -> PosteriorCurvePayload:
    """Compute standardized-scale prior/posterior density curves & CrI via `jaspbayes_rs`."""
    jb = import_jaspbayes()
    if prior_type == "default":
        res = jb.ttest_posterior_summary(
            float(t_stat),
            int(n1),
            int(n2) if n2 is not None else None,
            rscale=float(scale),
            alternative=alternative,
            ci_level=float(ci_level),
            n_points=250,
        )
    else:
        res = jb.informed_posterior_summary(
            float(t_stat),
            int(n1),
            int(n2) if n2 is not None else None,
            prior_type=prior_type,
            location=float(location),
            scale=float(scale),
            df=float(df),
            alternative=alternative,
            ci_level=float(ci_level),
            n_points=250,
        )
    rs_x = np.asarray(res["x"], dtype=np.float64)
    rs_post = np.asarray(res["posterior_density"], dtype=np.float64)
    med = float(res["median"])
    ci_lo = float(res["ci_lower"])
    ci_hi = float(res["ci_upper"])

    ci_span = max(ci_hi - ci_lo, 0.1) if (math.isfinite(ci_lo) and math.isfinite(ci_hi)) else 0.5
    if prior_type == "default":
        pr_lo, pr_hi = -2.0, 2.0
    else:
        pr_lo = min(-2.0, float(location) - 2.0 * float(scale))
        pr_hi = max(2.0, float(location) + 2.0 * float(scale))
    lo_x = min(pr_lo, ci_lo - 1.0 * ci_span) if math.isfinite(ci_lo) else pr_lo
    hi_x = max(pr_hi, ci_hi + 1.0 * ci_span) if math.isfinite(ci_hi) else pr_hi
    if alternative == "greater":
        lo_x = 0.0
    elif alternative == "less":
        hi_x = 0.0

    pts: list[np.ndarray] = [np.array([lo_x, hi_x], dtype=np.float64)]
    if lo_x < 0.0 < hi_x:
        pts.append(np.array([0.0], dtype=np.float64))
    inner = rs_x[(rs_x >= lo_x) & (rs_x <= hi_x)]
    if inner.size > 0:
        pts.append(inner)
    if rs_x.size > 0 and lo_x < rs_x[0] - 1e-9:
        pts.append(np.linspace(lo_x, float(rs_x[0]), 60))
    if rs_x.size > 0 and hi_x > rs_x[-1] + 1e-9:
        pts.append(np.linspace(float(rs_x[-1]), hi_x, 60))
    x_out = np.unique(np.concatenate(pts))
    prior_out = _prior_density_vec(x_out, prior_type, location, scale, df, alternative)
    post_out = np.interp(x_out, rs_x, rs_post, left=0.0, right=0.0) if rs_x.size > 0 else np.zeros_like(x_out)
    return PosteriorCurvePayload(
        x=[float(v) for v in x_out.tolist()],
        prior_density=[float(v) for v in prior_out.tolist()],
        posterior_density=[float(v) for v in post_out.tolist()],
        median=med,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
    )


def _eval_seq_ind_prefix(
    vals: np.ndarray,
    is_g1: np.ndarray,
    is_g2: np.ndarray,
    k: int,
    lower_smd: float,
    upper_smd: float,
    rscale: float,
    alternative: Alternative,
    jb: Any,
) -> tuple[float, float]:
    g1 = vals[:k][is_g1[:k]]
    g2 = vals[:k][is_g2[:k]]
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return (1.0, 0.0)
    m1, s1 = safe_mean_and_std(g1, ddof=1)
    m2, s2 = safe_mean_and_std(g2, ddof=1)
    s_max = max(abs(s1), abs(s2))
    if not (math.isfinite(s1) and math.isfinite(s2) and math.isfinite(s_max)) or s_max <= 0.0:
        return (1.0, 0.0)
    u1, u2 = s1 / s_max, s2 / s_max
    sp = s_max * math.sqrt(((n1 - 1) * (u1 * u1) + (n2 - 1) * (u2 * u2)) / (n1 + n2 - 2))
    if sp <= 0.0:
        return (1.0, 0.0)
    t_val = (m1 - m2) / (sp * math.sqrt(1.0 / n1 + 1.0 / n2))
    if not math.isfinite(t_val):
        return (1.0, 0.0)
    res = jb.equivalence_ttest_bf(
        t_val,
        n1,
        n2,
        lower=lower_smd,
        upper=upper_smd,
        prior_type="default",
        scale=rscale,
        alternative=alternative,
    )
    return (float(res["bf_in_out"]), float(res["log_bf_in_out"]))


@jasp.step(cache="auto")
def compute_sequential_ind_step(
    sub: jasp.DatasetView,
    var: str,
    group_col: str,
    level1: str,
    level2: str,
    lower_smd: float,
    upper_smd: float,
    rscale: float,
    alternative: Alternative,
    listwise_vars: list[str] | None = None,
) -> dict[str, list[Any]]:
    jb = import_jaspbayes()
    raw = sub.to_polars().filter(pl.col(group_col).is_not_null())
    if listwise_vars:
        cols = list(dict.fromkeys([*listwise_vars, group_col]))
        df = raw.select(cols).drop_nulls()
        for col in listwise_vars:
            df = df.filter(pl.col(col).cast(pl.Float64).is_finite())
        df = df.select([var, group_col])
    else:
        df = raw.select([var, group_col]).drop_nulls()
    df = df.filter(pl.col(var).cast(pl.Float64).is_finite())
    vals = df.get_column(var).cast(pl.Float64).to_numpy()
    grp_str = df.get_column(group_col).cast(pl.String)
    is_g1 = (grp_str == level1).to_numpy()
    is_g2 = (grp_str == level2).to_numpy()
    n_tot = len(vals)
    if n_tot < 2:
        return {"n": [], "bf10": [], "log_bf10": []}
    seq = jbayes.run_sequential_bf(
        n_tot,
        lambda k: _eval_seq_ind_prefix(vals, is_g1, is_g2, k, lower_smd, upper_smd, rscale, alternative, jb),
        min_n=1,
        max_points=200,
        dense_prefix=40,
        on_error_bf=1.0,
    )
    return seq.to_dict()


@jasp.step(cache="auto")
def compute_sequential_one_or_paired_step(
    sub: jasp.DatasetView,
    var1: str,
    var2: str | None,
    mu: float,
    lower_smd: float,
    upper_smd: float,
    rscale: float,
    alternative: Alternative,
    listwise_vars: list[str] | None = None,
) -> dict[str, list[Any]]:
    jb = import_jaspbayes()
    if var2 is not None:
        x, y = extract_paired(sub, var1, var2, listwise_vars)
        d = x - y
    else:
        d = extract_one_sample(sub, var1, listwise_vars) - mu
    n_tot = len(d)
    if n_tot < 2:
        return {"n": [], "bf10": [], "log_bf10": []}

    def _eval(k: int) -> tuple[float, float]:
        if k < 2:
            return (1.0, 0.0)
        dk = d[:k]
        mean_k, sd = safe_mean_and_std(dk, ddof=1)
        if not math.isfinite(sd) or sd <= 0.0:
            return (1.0, 0.0)
        t_val = mean_k / (sd / math.sqrt(k))
        if not math.isfinite(t_val):
            return (1.0, 0.0)
        res = jb.equivalence_ttest_bf(
            t_val,
            k,
            None,
            lower=lower_smd,
            upper=upper_smd,
            prior_type="default",
            scale=rscale,
            alternative=alternative,
        )
        return (float(res["bf_in_out"]), float(res["log_bf_in_out"]))

    seq = jbayes.run_sequential_bf(
        n_tot,
        _eval,
        min_n=1,
        max_points=200,
        dense_prefix=40,
        on_error_bf=1.0,
    )
    return seq.to_dict()


def _main_bayes_rows(
    res: BayesEquivalenceResult,
    bf_type: jg.BFType,
    *,
    disp_var: str | None = None,
    d1: str | None = None,
    d2: str | None = None,
) -> list[dict[str, Any]]:
    in_first = bf_type in ("BF10", "LogBF10")
    t1 = "Overlapping (inside vs. all)" if in_first else "Overlapping (all vs. inside)"
    t2 = "Overlapping (outside vs. all)" if in_first else "Overlapping (all vs. outside)"
    t3 = "Non-overlapping (inside vs. outside)" if in_first else "Non-overlapping (outside vs. inside)"

    bf1 = jbayes.recode_bf(res.bf_in_all, bf_type)
    bf2 = jbayes.recode_bf(res.bf_out_all, bf_type)
    bf3 = jbayes.recode_bf(res.bf_in_out, bf_type, log_bf10=res.log_bf_in_out)

    if d1 is not None and d2 is not None:
        return [
            {"variable1": d1, "separator": "-", "variable2": d2, "type": t1, "statistic": "δ ∈ I vs. H₁", "bf": bf1, "error": None},
            {"variable1": "", "separator": "", "variable2": "", "type": t2, "statistic": "δ ∉ I vs. H₁", "bf": bf2, "error": None},
            {"variable1": "", "separator": "", "variable2": "", "type": t3, "statistic": "δ ∈ I vs. δ ∉ I", "bf": bf3, "error": None},
        ]
    return [
        {"variable": disp_var, "type": t1, "statistic": "δ ∈ I vs. H₁", "bf": bf1, "error": None},
        {"variable": disp_var, "type": t2, "statistic": "δ ∉ I vs. H₁", "bf": bf2, "error": None},
        {"variable": disp_var, "type": t3, "statistic": "δ ∈ I vs. δ ∉ I", "bf": bf3, "error": None},
    ]


def _bayes_main_cols(bf_type: jg.BFType, *, paired: bool = False) -> list[jasp.TableColumn]:
    bf_lbl = equivalence_bf_header(bf_type)
    if paired:
        return [
            jasp.TableColumn(key="variable1", label="", type="string"),
            jasp.TableColumn(key="separator", label="", type="string"),
            jasp.TableColumn(key="variable2", label="", type="string"),
            jasp.TableColumn(key="type", label="Type", type="string"),
            jasp.TableColumn(key="statistic", label="Model Comparison", type="string"),
            jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
            jasp.TableColumn(key="error", label="error %", type="number"),
        ]
    return [
        jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
        jasp.TableColumn(key="type", label="Type", type="string"),
        jasp.TableColumn(key="statistic", label="Model Comparison", type="string"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
        jasp.TableColumn(key="error", label="error %", type="number"),
    ]


def _scale_footnotes(
    opts_boundstype: str,
    lower_orig: float,
    upper_orig: float,
    res: BayesEquivalenceResult | None,
    row_idx: int | None,
    slug_id: str,
    *,
    is_table_level: bool = False,
) -> list[jasp.Footnote]:
    fns: list[jasp.Footnote] = []
    if is_table_level:
        if opts_boundstype == "cohensD":
            fns.append(
                jasp.Footnote(
                    id="fn_interval",
                    text=f"I ranges from {format_bound(lower_orig)} to {format_bound(upper_orig)} on the Cohen's d scale.",
                )
            )
        fns.append(
            jasp.Footnote(
                id="fn_engine",
                text="Computed with pure-Rust log-space adaptive quadrature (jaspbayes-rs, relative tolerance 1e-10).",
            )
        )
        return fns
    if opts_boundstype == "raw" and res is not None and row_idx is not None:
        fns.append(
            jasp.Footnote(
                id=safe_slug("fn_raw_int", slug_id),
                text=(
                    f"I ranges from {format_bound(lower_orig)} to {format_bound(upper_orig)} on the raw scale "
                    f"(corresponding to [{format_smd(res.lower_smd)}, {format_smd(res.upper_smd)}] on the Cohen's d scale)."
                ),
                target=jasp.FootnoteTarget(row=row_idx, col="statistic"),
            )
        )
        fns.append(
            jasp.Footnote(
                id=safe_slug("fn_raw_prior", slug_id),
                text=f"The prior distribution on the raw scale corresponds to {res.prior_spec.label} on the Cohen's d scale.",
                target=jasp.FootnoteTarget(row=row_idx, col="statistic"),
            )
        )
    return fns


def _emit_prior_posterior_plot(
    report: jasp.Report,
    *,
    plot_id: str,
    title: str,
    res: BayesEquivalenceResult,
    boundstype: str,
    lower_orig: float,
    upper_orig: float,
    alternative: Alternative,
    bf_type: jg.BFType,
    show_additional_info: bool,
    width: int,
    height: int,
) -> None:
    if res.bf_in_out == 0.0 or not math.isfinite(res.bf_in_out):
        report.callout(
            safe_slug("callout_pp", plot_id),
            f"{title}: Prior and posterior plot is unavailable when the Bayes factor is 0 or Inf.",
            level="info",
            title=title,
        )
        return
    curve = compute_equivalence_posterior_curve_step(
        res.t_stat,
        res.n1,
        res.n2,
        res.prior_spec.prior_type,
        res.prior_spec.location,
        res.prior_spec.scale,
        res.prior_spec.df,
        alternative,
        0.95,
    )
    if boundstype == "raw":
        sd = res.sd_ref
        x = np.asarray(curve.x, dtype=np.float64) * sd
        pr = np.asarray(curve.prior_density, dtype=np.float64) / sd
        po = np.asarray(curve.posterior_density, dtype=np.float64) / sd
        med = curve.median * sd
        ci_lo = curve.ci_lower * sd
        ci_hi = curve.ci_upper * sd
        lo_b, hi_b = lower_orig, upper_orig
        param_lbl = "Mean Difference (Raw)"
    else:
        x = np.asarray(curve.x, dtype=np.float64)
        pr = np.asarray(curve.prior_density, dtype=np.float64)
        po = np.asarray(curve.posterior_density, dtype=np.float64)
        med = curve.median
        ci_lo = curve.ci_lower
        ci_hi = curve.ci_upper
        lo_b, hi_b = res.lower_smd, res.upper_smd
        param_lbl = "Effect size δ"

    chart = equivalence_prior_posterior_plot(
        x,
        pr,
        po,
        lower_bound=lo_b,
        upper_bound=hi_b,
        bf_in_out=res.bf_in_out,
        log_bf_in_out=res.log_bf_in_out,
        median=med,
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        ci_level=0.95,
        prior_prob_in=res.prior_prob_in,
        post_prob_in=res.post_prob_in,
        parameter_label=param_lbl,
        bf_type=bf_type,
        show_additional_info=show_additional_info,
        width=max(width, 420),
        height=height,
    )
    report.plot(
        plot_id,
        title,
        chart,
        width=max(width, 420),
        height=height + (80 if show_additional_info else 0),
    )


def _pooled_t_and_sd(split_n1: int, split_n2: int, m1: float, m2: float, s1: float, s2: float) -> tuple[float, float]:
    s_max = max(abs(s1), abs(s2))
    if not math.isfinite(s_max) or s_max <= 0.0:
        raise ValueError("Pooled standard error is 0.")
    u1, u2 = s1 / s_max, s2 / s_max
    sp2_u = ((split_n1 - 1) * (u1 * u1) + (split_n2 - 1) * (u2 * u2)) / (split_n1 + split_n2 - 2)
    sp = s_max * math.sqrt(max(sp2_u, 0.0))
    se_diff = sp * math.sqrt(1.0 / split_n1 + 1.0 / split_n2)
    if se_diff <= 0.0:
        raise ValueError("Pooled standard error is 0.")
    return (m1 - m2) / se_diff, sp


@jasp.analysis("EquivalenceBayesianIndependentSamplesTTest")
def equivalence_bayesian_independent(
    data: jasp.Dataset, opts: EquivalenceBayesianIndependentOptions
) -> jasp.Report:
    """Bayesian Equivalence Independent Samples T-Test via `jaspbayes_rs.equivalence_ttest_bf`."""
    report = jasp.Report()
    main_cols = _bayes_main_cols(opts.bayesFactorType, paired=False)

    if not opts.variables or not opts.groupingVariable:
        report.table("equivalence_bayes_ind_main", "Equivalence Bayesian Independent Samples T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one dependent variable and a grouping variable with 2 levels to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    alternative = normalize_alternative(opts.alternative)
    low_orig, high_orig = resolve_bayesian_bounds(
        alternative,
        opts.equivalenceRegion,
        opts.lowerbound,
        opts.upperbound,
        opts.lower_max,
        opts.upper_min,
        opts.upperbound_greater,
        opts.lowerbound_less,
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
    main_fns: list[jasp.Footnote] = _scale_footnotes(opts.boundstype, low_orig, high_orig, None, None, "", is_table_level=True)
    desc_rows: list[dict[str, Any]] = []
    desc_fns: list[jasp.Footnote] = []
    mass_rows: list[dict[str, Any]] = []
    mass_fns: list[jasp.Footnote] = []
    computed: list[tuple[int, str, str, jasp.DatasetView, BayesEquivalenceResult]] = []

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
            msg = err or f"Unable to compute Bayes factor for '{disp_var}'."
            r_m = len(main_rows)
            main_rows.append({"variable": disp_var, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            if opts.descriptives:
                r_d = len(desc_rows)
                desc_rows.append({"variable": disp_var, "level": float("nan"), "N": None, "mean": None, "sd": None, "se": None, "ci_lo": None, "ci_hi": None})
                desc_fns.append(jasp.Footnote(id=safe_slug("fn_err_d", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_d, col="level")))
            if opts.massPriorPosterior:
                r_ma = len(mass_rows)
                mass_rows.append({"variable": disp_var, "section": None, "priorMass": float("nan"), "posteriorMass": float("nan")})
                mass_fns.append(jasp.Footnote(id=safe_slug("fn_err_ma", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_ma, col="priorMass")))
            continue

        try:
            t_val, pooled_sd = _pooled_t_and_sd(split.n1, split.n2, split.mean1, split.mean2, split.sd1, split.sd2)
            lo_smd, hi_smd, prior_spec = resolve_prior_and_bounds_smd(
                boundstype=opts.boundstype,
                lower_raw_or_smd=low_orig,
                upper_raw_or_smd=high_orig,
                sd_val=pooled_sd,
                effect_size_standardized=opts.effectSizeStandardized,
                prior_width=opts.priorWidth,
                informative_dist=opts.informativeStandardizedEffectSize,
                inf_cauchy_loc=opts.informativeCauchyLocation,
                inf_cauchy_scale=opts.informativeCauchyScale,
                inf_normal_mean=opts.informativeNormalMean,
                inf_normal_std=opts.informativeNormalStd,
                inf_t_loc=opts.informativeTLocation,
                inf_t_scale=opts.informativeTScale,
                inf_t_df=opts.informativeTDf,
                raw_dist=opts.rawEffectSize,
                raw_cauchy_loc=opts.rawCauchyLocation,
                raw_cauchy_scale=opts.rawCauchyScale,
                raw_normal_mean=opts.rawNormalMean,
                raw_normal_std=opts.rawNormalStd,
                raw_t_loc=opts.rawTLocation,
                raw_t_scale=opts.rawTScale,
                raw_t_df=opts.rawTDf,
            )
            res = compute_equivalence_bf_step(
                t_val, split.n1, split.n2, lo_smd, hi_smd, pooled_sd, prior_spec, alternative
            )
        except ValueError as exc:
            msg = str(exc)
            r_m = len(main_rows)
            main_rows.append({"variable": disp_var, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            continue

        row_start = len(main_rows)
        main_rows.extend(_main_bayes_rows(res, opts.bayesFactorType, disp_var=disp_var))
        main_fns.extend(_scale_footnotes(opts.boundstype, low_orig, high_orig, res, row_start, f"{idx}_{var}"))
        computed.append((idx, var, disp_var, v_sub, res))

        if opts.descriptives:
            x, y = extract_two_groups(v_sub, var, opts.groupingVariable, level1, level2, listwise_vars)
            ps1 = posterior_summary_group_mean(x, 0.95)
            ps2 = posterior_summary_group_mean(y, 0.95)
            desc_rows.extend(
                [
                    {"variable": disp_var, "level": split.level1, "N": split.n1, "mean": split.mean1, "sd": split.sd1, "se": split.se1, "ci_lo": ps1["ci_lower"], "ci_hi": ps1["ci_upper"]},
                    {"variable": disp_var, "level": split.level2, "N": split.n2, "mean": split.mean2, "sd": split.sd2, "se": split.se2, "ci_lo": ps2["ci_lower"], "ci_hi": ps2["ci_upper"]},
                ]
            )
        if opts.massPriorPosterior:
            mass_rows.extend(
                [
                    {"variable": disp_var, "section": "δ ∈ I", "priorMass": res.prior_prob_in, "posteriorMass": res.post_prob_in},
                    {"variable": disp_var, "section": "δ ∉ I", "priorMass": res.prior_prob_out, "posteriorMass": res.post_prob_out},
                ]
            )

    if alternative == "greater":
        main_fns.append(jasp.Footnote(id="fn_alt", text=f"For all tests, the alternative hypothesis specifies that group {level1} is greater than group {level2}."))
    elif alternative == "less":
        main_fns.append(jasp.Footnote(id="fn_alt", text=f"For all tests, the alternative hypothesis specifies that group {level1} is less than group {level2}."))

    report.table("equivalence_bayes_ind_main", "Equivalence Bayesian Independent Samples T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)

    if opts.descriptives:
        ot = "95% Credible Interval"
        report.table(
            "equivalence_bayes_ind_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="level", label="Group", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=ot),
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=ot),
            ],
            rows=desc_rows,
            footnotes=desc_fns,
        )

    if opts.massPriorPosterior:
        report.table(
            "equivalence_bayes_ind_mass",
            "Prior and Posterior Mass Table",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="section", label="Section", type="string"),
                jasp.TableColumn(key="priorMass", label="Prior Mass", type="number"),
                jasp.TableColumn(key="posteriorMass", label="Posterior Mass", type="number"),
            ],
            rows=mass_rows,
            footnotes=mass_fns,
        )

    if opts.priorandposterior:
        for idx, var, disp_var, _, res in computed:
            _emit_prior_posterior_plot(
                report,
                plot_id=safe_slug("plots/prior_posterior", str(idx), var),
                title=f"Prior and Posterior — {disp_var}",
                res=res,
                boundstype=opts.boundstype,
                lower_orig=low_orig,
                upper_orig=high_orig,
                alternative=alternative,
                bf_type=opts.bayesFactorType,
                show_additional_info=opts.priorandposteriorAdditionalInfo,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    if opts.plotSequentialAnalysis:
        if opts.effectSizeStandardized != "default" or opts.boundstype == "raw":
            report.callout(
                "seq_unsupported",
                "Sequential analysis plot is currently only supported for default standardized Cauchy priors.",
                level="info",
                title="Sequential Analysis",
            )
        else:
            for idx, var, disp_var, v_sub, res in computed:
                if res.bf_in_out == 0.0 or not math.isfinite(res.bf_in_out):
                    report.callout(
                        safe_slug("callout_seq", str(idx), var),
                        f"Sequential analysis for '{disp_var}' is unavailable when the Bayes factor is 0 or Inf.",
                        level="info",
                        title=f"Sequential Analysis — {disp_var}",
                    )
                    continue
                seq = compute_sequential_ind_step(
                    v_sub, var, opts.groupingVariable, level1, level2, res.lower_smd, res.upper_smd, opts.priorWidth, alternative, listwise_vars
                )
                if not seq["n"]:
                    continue
                rob = (
                    {
                        "Wide (r = 1)": compute_sequential_ind_step(
                            v_sub, var, opts.groupingVariable, level1, level2, res.lower_smd, res.upper_smd, 1.0, alternative, listwise_vars
                        ),
                        "Ultrawide (r = √2)": compute_sequential_ind_step(
                            v_sub, var, opts.groupingVariable, level1, level2, res.lower_smd, res.upper_smd, math.sqrt(2.0), alternative, listwise_vars
                        ),
                    }
                    if opts.plotSequentialAnalysisRobustness
                    else None
                )
                chart = equivalence_sequential_plot(
                    seq["n"],
                    seq["bf10"],
                    log_bf_in_out=seq["log_bf10"],
                    bf_type=opts.bayesFactorType,
                    robustness_curves=rob,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight,
                )
                report.plot(
                    safe_slug("plots/sequential", str(idx), var),
                    f"Sequential Analysis — {disp_var}",
                    chart,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight + 80,
                )

    return report


@jasp.analysis("EquivalenceBayesianPairedSamplesTTest")
def equivalence_bayesian_paired(
    data: jasp.Dataset, opts: EquivalenceBayesianPairedOptions
) -> jasp.Report:
    """Bayesian Equivalence Paired Samples T-Test via `jaspbayes_rs.equivalence_ttest_bf`."""
    report = jasp.Report()
    main_cols = _bayes_main_cols(opts.bayesFactorType, paired=True)

    valid_pairs = [(a, b) for a, b in opts.pairs if a and b]
    if not valid_pairs:
        report.table("equivalence_bayes_paired_main", "Equivalence Bayesian Paired Samples T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable pair to run the analysis.",
            level="info",
            title="Waiting for variable pairs",
        )
        return report

    alternative = normalize_alternative(opts.alternative)
    low_orig, high_orig = resolve_bayesian_bounds(
        alternative,
        opts.equivalenceRegion,
        opts.lowerbound,
        opts.upperbound,
        opts.lower_max,
        opts.upper_min,
        opts.upperbound_greater,
        opts.lowerbound_less,
    )
    all_vars = list(dict.fromkeys(v for pair in valid_pairs for v in pair))
    col_display_map = {v: data.display_name(v) for v in all_vars}
    use_listwise = opts.missingValues == "excludeListwise" and len(all_vars) > 2
    listwise_vars = sorted(all_vars) if use_listwise else None
    full_sub = data.select(all_vars) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_fns: list[jasp.Footnote] = _scale_footnotes(opts.boundstype, low_orig, high_orig, None, None, "", is_table_level=True)
    mass_rows: list[dict[str, Any]] = []
    mass_fns: list[jasp.Footnote] = []
    computed: list[tuple[int, str, str, str, jasp.DatasetView, BayesEquivalenceResult]] = []

    for idx, (v1, v2) in enumerate(valid_pairs):
        d1, d2 = col_display_map[v1], col_display_map[v2]
        pair_label = f"{d1} - {d2}"
        p_sub = full_sub if full_sub is not None else data.select(list(dict.fromkeys([v1, v2])))
        summary, err = check_and_summarize_paired(
            p_sub, v1, v2, d1, d2, listwise_vars, col_display_map=col_display_map
        )
        if err is not None or summary is None:
            msg = err or f"Unable to compute Bayes factor for '{pair_label}'."
            r_m = len(main_rows)
            main_rows.append({"variable1": d1, "separator": "-", "variable2": d2, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), v1, v2), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            if opts.massPriorPosterior:
                r_ma = len(mass_rows)
                mass_rows.append({"variable1": d1, "separator": "-", "variable2": d2, "section": None, "priorMass": float("nan"), "posteriorMass": float("nan")})
                mass_fns.append(jasp.Footnote(id=safe_slug("fn_err_ma", str(idx), v1, v2), text=msg, target=jasp.FootnoteTarget(row=r_ma, col="priorMass")))
            continue

        try:
            t_val = summary.mean_diff / summary.se_diff
            lo_smd, hi_smd, prior_spec = resolve_prior_and_bounds_smd(
                boundstype=opts.boundstype,
                lower_raw_or_smd=low_orig,
                upper_raw_or_smd=high_orig,
                sd_val=summary.sd_diff,
                effect_size_standardized=opts.effectSizeStandardized,
                prior_width=opts.priorWidth,
                informative_dist=opts.informativeStandardizedEffectSize,
                inf_cauchy_loc=opts.informativeCauchyLocation,
                inf_cauchy_scale=opts.informativeCauchyScale,
                inf_normal_mean=opts.informativeNormalMean,
                inf_normal_std=opts.informativeNormalStd,
                inf_t_loc=opts.informativeTLocation,
                inf_t_scale=opts.informativeTScale,
                inf_t_df=opts.informativeTDf,
                raw_dist=opts.rawEffectSize,
                raw_cauchy_loc=opts.rawCauchyLocation,
                raw_cauchy_scale=opts.rawCauchyScale,
                raw_normal_mean=opts.rawNormalMean,
                raw_normal_std=opts.rawNormalStd,
                raw_t_loc=opts.rawTLocation,
                raw_t_scale=opts.rawTScale,
                raw_t_df=opts.rawTDf,
            )
            res = compute_equivalence_bf_step(
                t_val, summary.n, None, lo_smd, hi_smd, summary.sd_diff, prior_spec, alternative
            )
        except ValueError as exc:
            msg = str(exc)
            r_m = len(main_rows)
            main_rows.append({"variable1": d1, "separator": "-", "variable2": d2, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), v1, v2), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            continue

        row_start = len(main_rows)
        main_rows.extend(_main_bayes_rows(res, opts.bayesFactorType, d1=d1, d2=d2))
        main_fns.extend(_scale_footnotes(opts.boundstype, low_orig, high_orig, res, row_start, f"{idx}_{v1}_{v2}"))
        computed.append((idx, v1, v2, pair_label, p_sub, res))

        if opts.massPriorPosterior:
            mass_rows.extend(
                [
                    {"variable1": d1, "separator": "-", "variable2": d2, "section": "δ ∈ I", "priorMass": res.prior_prob_in, "posteriorMass": res.post_prob_in},
                    {"variable1": "", "separator": "", "variable2": "", "section": "δ ∉ I", "priorMass": res.prior_prob_out, "posteriorMass": res.post_prob_out},
                ]
            )

    if alternative == "greater":
        main_fns.append(jasp.Footnote(id="fn_alt", text="For all tests, the alternative hypothesis specifies that Measure 1 is greater than Measure 2."))
    elif alternative == "less":
        main_fns.append(jasp.Footnote(id="fn_alt", text="For all tests, the alternative hypothesis specifies that Measure 1 is less than Measure 2."))

    report.table("equivalence_bayes_paired_main", "Equivalence Bayesian Paired Samples T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)

    if opts.descriptives:
        desc_rows: list[dict[str, Any]] = []
        for var in all_vars:
            vals = extract_one_sample(
                full_sub if full_sub is not None else data.select([var]),
                var,
                listwise_vars if use_listwise else None,
            )
            ps = posterior_summary_group_mean(vals, 0.95)
            desc_rows.append(
                {
                    "variable": col_display_map[var],
                    "N": len(vals),
                    "mean": ps["mean"],
                    "sd": ps["sd"],
                    "se": ps["se"],
                    "ci_lo": ps["ci_lower"],
                    "ci_hi": ps["ci_upper"],
                }
            )
        ot = "95% Credible Interval"
        report.table(
            "equivalence_bayes_paired_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=ot),
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=ot),
            ],
            rows=desc_rows,
        )

    if opts.massPriorPosterior:
        report.table(
            "equivalence_bayes_paired_mass",
            "Equivalence Mass Table",
            columns=[
                jasp.TableColumn(key="variable1", label="", type="string"),
                jasp.TableColumn(key="separator", label="", type="string"),
                jasp.TableColumn(key="variable2", label="", type="string"),
                jasp.TableColumn(key="section", label="Section", type="string"),
                jasp.TableColumn(key="priorMass", label="Prior Mass", type="number"),
                jasp.TableColumn(key="posteriorMass", label="Posterior Mass", type="number"),
            ],
            rows=mass_rows,
            footnotes=mass_fns,
        )

    if opts.priorandposterior:
        for idx, v1, v2, pair_label, _, res in computed:
            _emit_prior_posterior_plot(
                report,
                plot_id=safe_slug("plots/prior_posterior", str(idx), v1, v2),
                title=f"Prior and Posterior — {pair_label}",
                res=res,
                boundstype=opts.boundstype,
                lower_orig=low_orig,
                upper_orig=high_orig,
                alternative=alternative,
                bf_type=opts.bayesFactorType,
                show_additional_info=opts.priorandposteriorAdditionalInfo,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    if opts.plotSequentialAnalysis:
        if opts.effectSizeStandardized != "default" or opts.boundstype == "raw":
            report.callout(
                "seq_unsupported",
                "Sequential analysis plot is currently only supported for default standardized Cauchy priors.",
                level="info",
                title="Sequential Analysis",
            )
        else:
            for idx, v1, v2, pair_label, p_sub, res in computed:
                if res.bf_in_out == 0.0 or not math.isfinite(res.bf_in_out):
                    report.callout(
                        safe_slug("callout_seq", str(idx), v1, v2),
                        f"Sequential analysis for '{pair_label}' is unavailable when the Bayes factor is 0 or Inf.",
                        level="info",
                        title=f"Sequential Analysis — {pair_label}",
                    )
                    continue
                seq = compute_sequential_one_or_paired_step(
                    p_sub, v1, v2, 0.0, res.lower_smd, res.upper_smd, opts.priorWidth, alternative, listwise_vars
                )
                if not seq["n"]:
                    continue
                rob = (
                    {
                        "Wide (r = 1)": compute_sequential_one_or_paired_step(
                            p_sub, v1, v2, 0.0, res.lower_smd, res.upper_smd, 1.0, alternative, listwise_vars
                        ),
                        "Ultrawide (r = √2)": compute_sequential_one_or_paired_step(
                            p_sub, v1, v2, 0.0, res.lower_smd, res.upper_smd, math.sqrt(2.0), alternative, listwise_vars
                        ),
                    }
                    if opts.plotSequentialAnalysisRobustness
                    else None
                )
                chart = equivalence_sequential_plot(
                    seq["n"],
                    seq["bf10"],
                    log_bf_in_out=seq["log_bf10"],
                    bf_type=opts.bayesFactorType,
                    robustness_curves=rob,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight,
                )
                report.plot(
                    safe_slug("plots/sequential", str(idx), v1, v2),
                    f"Sequential Analysis — {pair_label}",
                    chart,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight + 80,
                )

    return report


@jasp.analysis("EquivalenceBayesianOneSampleTTest")
def equivalence_bayesian_one_sample(
    data: jasp.Dataset, opts: EquivalenceBayesianOneSampleOptions
) -> jasp.Report:
    """Bayesian Equivalence One Sample T-Test via `jaspbayes_rs.equivalence_ttest_bf`."""
    report = jasp.Report()
    main_cols = _bayes_main_cols(opts.bayesFactorType, paired=False)

    if not opts.variables:
        report.table("equivalence_bayes_one_main", "Equivalence Bayesian One Sample T-Test", columns=main_cols, rows=[])
        report.callout(
            "setup_hint",
            "Select at least one variable to run the analysis.",
            level="info",
            title="Waiting for variables",
        )
        return report

    alternative = normalize_alternative(opts.alternative)
    low_orig, high_orig = resolve_bayesian_bounds(
        alternative,
        opts.equivalenceRegion,
        opts.lowerbound,
        opts.upperbound,
        opts.lower_max,
        opts.upper_min,
        opts.upperbound_greater,
        opts.lowerbound_less,
    )
    col_display_map = {v: data.display_name(v) for v in opts.variables}
    use_listwise = opts.missingValues == "excludeListwise" and len(opts.variables) > 1
    listwise_vars = sorted(set(opts.variables)) if use_listwise else None
    full_sub = data.select(opts.variables) if use_listwise else None

    main_rows: list[dict[str, Any]] = []
    main_fns: list[jasp.Footnote] = _scale_footnotes(opts.boundstype, low_orig, high_orig, None, None, "", is_table_level=True)
    desc_rows: list[dict[str, Any]] = []
    desc_fns: list[jasp.Footnote] = []
    mass_rows: list[dict[str, Any]] = []
    mass_fns: list[jasp.Footnote] = []
    computed: list[tuple[int, str, str, jasp.DatasetView, BayesEquivalenceResult]] = []

    for idx, var in enumerate(opts.variables):
        disp_var = col_display_map[var]
        v_sub = full_sub if full_sub is not None else data.select([var])
        summary, err = check_and_summarize_one_sample(
            v_sub, var, disp_var, listwise_vars, col_display_map=col_display_map
        )
        if err is not None or summary is None:
            msg = err or f"Unable to compute Bayes factor for '{disp_var}'."
            r_m = len(main_rows)
            main_rows.append({"variable": disp_var, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            if opts.descriptives:
                r_d = len(desc_rows)
                desc_rows.append({"variable": disp_var, "N": float("nan"), "mean": None, "sd": None, "se": None, "ci_lo": None, "ci_hi": None})
                desc_fns.append(jasp.Footnote(id=safe_slug("fn_err_d", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_d, col="N")))
            if opts.massPriorPosterior:
                r_ma = len(mass_rows)
                mass_rows.append({"variable": disp_var, "section": None, "priorMass": float("nan"), "posteriorMass": float("nan")})
                mass_fns.append(jasp.Footnote(id=safe_slug("fn_err_ma", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_ma, col="priorMass")))
            continue

        try:
            t_val = (summary.mean - opts.mu) / summary.se
            lo_smd, hi_smd, prior_spec = resolve_prior_and_bounds_smd(
                boundstype=opts.boundstype,
                lower_raw_or_smd=low_orig,
                upper_raw_or_smd=high_orig,
                sd_val=summary.sd,
                effect_size_standardized=opts.effectSizeStandardized,
                prior_width=opts.priorWidth,
                informative_dist=opts.informativeStandardizedEffectSize,
                inf_cauchy_loc=opts.informativeCauchyLocation,
                inf_cauchy_scale=opts.informativeCauchyScale,
                inf_normal_mean=opts.informativeNormalMean,
                inf_normal_std=opts.informativeNormalStd,
                inf_t_loc=opts.informativeTLocation,
                inf_t_scale=opts.informativeTScale,
                inf_t_df=opts.informativeTDf,
                raw_dist=opts.rawEffectSize,
                raw_cauchy_loc=opts.rawCauchyLocation,
                raw_cauchy_scale=opts.rawCauchyScale,
                raw_normal_mean=opts.rawNormalMean,
                raw_normal_std=opts.rawNormalStd,
                raw_t_loc=opts.rawTLocation,
                raw_t_scale=opts.rawTScale,
                raw_t_df=opts.rawTDf,
            )
            res = compute_equivalence_bf_step(
                t_val, summary.n, None, lo_smd, hi_smd, summary.sd, prior_spec, alternative
            )
        except ValueError as exc:
            msg = str(exc)
            r_m = len(main_rows)
            main_rows.append({"variable": disp_var, "type": None, "statistic": float("nan"), "bf": None, "error": None})
            main_fns.append(jasp.Footnote(id=safe_slug("fn_err_m", str(idx), var), text=msg, target=jasp.FootnoteTarget(row=r_m, col="statistic")))
            continue

        row_start = len(main_rows)
        main_rows.extend(_main_bayes_rows(res, opts.bayesFactorType, disp_var=disp_var))
        main_fns.extend(_scale_footnotes(opts.boundstype, low_orig, high_orig, res, row_start, f"{idx}_{var}"))
        computed.append((idx, var, disp_var, v_sub, res))

        if opts.descriptives:
            vals = extract_one_sample(v_sub, var, listwise_vars)
            ps = posterior_summary_group_mean(vals, 0.95)
            desc_rows.append(
                {
                    "variable": disp_var,
                    "N": summary.n,
                    "mean": summary.mean,
                    "sd": summary.sd,
                    "se": summary.se,
                    "ci_lo": ps["ci_lower"],
                    "ci_hi": ps["ci_upper"],
                }
            )
        if opts.massPriorPosterior:
            mass_rows.extend(
                [
                    {"variable": disp_var, "section": "δ ∈ I", "priorMass": res.prior_prob_in, "posteriorMass": res.post_prob_in},
                    {"variable": disp_var, "section": "δ ∉ I", "priorMass": res.prior_prob_out, "posteriorMass": res.post_prob_out},
                ]
            )

    if alternative == "greater":
        main_fns.append(jasp.Footnote(id="fn_alt", text=f"For all tests, the alternative hypothesis specifies that the mean is greater than {opts.mu:g}."))
    elif alternative == "less":
        main_fns.append(jasp.Footnote(id="fn_alt", text=f"For all tests, the alternative hypothesis specifies that the mean is less than {opts.mu:g}."))

    report.table("equivalence_bayes_one_main", "Equivalence Bayesian One Sample T-Test", columns=main_cols, rows=main_rows, footnotes=main_fns)

    if opts.descriptives:
        ot = "95% Credible Interval"
        report.table(
            "equivalence_bayes_one_descriptives",
            "Descriptives",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string"),
                jasp.TableColumn(key="N", label="N", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="sd", label="SD", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="ci_lo", label="Lower", type="number", overtitle=ot),
                jasp.TableColumn(key="ci_hi", label="Upper", type="number", overtitle=ot),
            ],
            rows=desc_rows,
            footnotes=desc_fns,
        )

    if opts.massPriorPosterior:
        report.table(
            "equivalence_bayes_one_mass",
            "Prior and Posterior Mass Table",
            columns=[
                jasp.TableColumn(key="variable", label="", type="string", combineAbove=True),
                jasp.TableColumn(key="section", label="Section", type="string"),
                jasp.TableColumn(key="priorMass", label="Prior Mass", type="number"),
                jasp.TableColumn(key="posteriorMass", label="Posterior Mass", type="number"),
            ],
            rows=mass_rows,
            footnotes=mass_fns,
        )

    if opts.priorandposterior:
        for idx, var, disp_var, _, res in computed:
            _emit_prior_posterior_plot(
                report,
                plot_id=safe_slug("plots/prior_posterior", str(idx), var),
                title=f"Prior and Posterior — {disp_var}",
                res=res,
                boundstype=opts.boundstype,
                lower_orig=low_orig,
                upper_orig=high_orig,
                alternative=alternative,
                bf_type=opts.bayesFactorType,
                show_additional_info=opts.priorandposteriorAdditionalInfo,
                width=opts.plotWidth,
                height=opts.plotHeight,
            )

    if opts.plotSequentialAnalysis:
        if opts.effectSizeStandardized != "default" or opts.boundstype == "raw":
            report.callout(
                "seq_unsupported",
                "Sequential analysis plot is currently only supported for default standardized Cauchy priors.",
                level="info",
                title="Sequential Analysis",
            )
        else:
            for idx, var, disp_var, v_sub, res in computed:
                if res.bf_in_out == 0.0 or not math.isfinite(res.bf_in_out):
                    report.callout(
                        safe_slug("callout_seq", str(idx), var),
                        f"Sequential analysis for '{disp_var}' is unavailable when the Bayes factor is 0 or Inf.",
                        level="info",
                        title=f"Sequential Analysis — {disp_var}",
                    )
                    continue
                seq = compute_sequential_one_or_paired_step(
                    v_sub, var, None, opts.mu, res.lower_smd, res.upper_smd, opts.priorWidth, alternative, listwise_vars
                )
                if not seq["n"]:
                    continue
                rob = (
                    {
                        "Wide (r = 1)": compute_sequential_one_or_paired_step(
                            v_sub, var, None, opts.mu, res.lower_smd, res.upper_smd, 1.0, alternative, listwise_vars
                        ),
                        "Ultrawide (r = √2)": compute_sequential_one_or_paired_step(
                            v_sub, var, None, opts.mu, res.lower_smd, res.upper_smd, math.sqrt(2.0), alternative, listwise_vars
                        ),
                    }
                    if opts.plotSequentialAnalysisRobustness
                    else None
                )
                chart = equivalence_sequential_plot(
                    seq["n"],
                    seq["bf10"],
                    log_bf_in_out=seq["log_bf10"],
                    bf_type=opts.bayesFactorType,
                    robustness_curves=rob,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight,
                )
                report.plot(
                    safe_slug("plots/sequential", str(idx), var),
                    f"Sequential Analysis — {disp_var}",
                    chart,
                    width=max(opts.plotWidth, 420),
                    height=opts.plotHeight + 80,
                )

    return report
