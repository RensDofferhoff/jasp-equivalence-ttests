"""Shared option models, QML coercion, data extraction, and helpers for `jasp_equivalence_ttests`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field, field_validator
from scipy import stats

import jasp
import jasp_bayes as jbayes
import jasp_graphs as jg
from jasp_stats import safe_mean_and_std

BoundsType = Literal["raw", "cohensD"]
EquivalenceRegion = Literal["region", "lower", "upper"]
MissingValues = Literal["excludeAnalysisByAnalysis", "excludeListwise"]
ClassicalTestType = Literal["students", "welchs"]
AlternativeQML = Literal["twoSided", "greater", "less"]
Alternative = Literal["two-sided", "greater", "less"]
EffectSizeStandardized = Literal["default", "informative", "raw"]
InformativePriorDist = Literal["cauchy", "normal", "t"]
PriorType = Literal["default", "cauchy", "normal", "t"]


def import_jaspbayes() -> Any:
    return jbayes.import_jaspbayes("Bayesian Equivalence T-Tests")


def normalize_alternative(val: Any) -> Alternative:
    s = str(val or "twoSided")
    if s in ("twoSided", "two-sided"):
        return "two-sided"
    if s == "greater":
        return "greater"
    if s == "less":
        return "less"
    raise ValueError(f"Unsupported alternative hypothesis: {val!r}")


def format_bound(v: float) -> str:
    if math.isinf(v):
        return "-∞" if v < 0 else "∞"
    return f"{v:g}"


def format_smd(v: float) -> str:
    if math.isinf(v):
        return "-Inf" if v < 0 else "Inf"
    return f"{v:.3g}"


def safe_slug(prefix: str, *parts: str) -> str:
    """Create a D11-token-safe node/footnote ID."""
    return jasp.slug_node_id("_".join((prefix, *parts)))


# ── Shared Summary Models ───────────────────────────────────────────────────


class GroupSplitSummary(BaseModel):
    var: str
    group_col: str
    level1: str
    level2: str
    n1: int
    n2: int
    mean1: float
    mean2: float
    sd1: float
    sd2: float
    se1: float
    se2: float


class OneSampleSummary(BaseModel):
    var: str
    n: int
    mean: float
    sd: float
    se: float


class PairedSummary(BaseModel):
    var1: str
    var2: str
    n: int
    mean_diff: float
    sd_diff: float
    se_diff: float
    mean1: float
    sd1: float
    se1: float
    n1: int
    mean2: float
    sd2: float
    se2: float
    n2: int
    r12: float = 0.0


class PriorSpec(BaseModel):
    prior_type: PriorType
    location: float
    scale: float
    df: float = 1.0
    label: str = ""


# ── Shared Data Extraction (Preserving Factor Level Order!) ─────────────────


def ordered_levels(raw: pl.DataFrame, group_col: str) -> list[str]:
    """Return canonical JASP factor level order via `jasp.factor_levels` (never raw `sorted()`)."""
    return jasp.factor_levels(raw.get_column(group_col))


def extract_two_groups(
    sub: jasp.DatasetView,
    var: str,
    group_col: str,
    level1: str,
    level2: str,
    listwise_vars: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract numeric arrays `(g1, g2)` preserving order and applying NA filtering."""
    raw = sub.to_polars()
    df = raw.filter(pl.col(group_col).is_not_null())
    if listwise_vars:
        cols = list(dict.fromkeys([*listwise_vars, group_col]))
        df = df.select(cols).drop_nulls()
        for col in listwise_vars:
            df = df.filter(pl.col(col).cast(pl.Float64).is_finite())
        df = df.select([var, group_col])
    else:
        df = df.select([var, group_col]).drop_nulls()
    df = df.filter(pl.col(var).cast(pl.Float64).is_finite())
    grp_str = df.get_column(group_col).cast(pl.String)
    x = df.filter(grp_str == level1).get_column(var).cast(pl.Float64).to_numpy()
    y = df.filter(grp_str == level2).get_column(var).cast(pl.Float64).to_numpy()
    return x, y


def check_and_summarize_independent(
    sub: jasp.DatasetView,
    var: str,
    disp_var: str,
    group_col: str,
    disp_group: str,
    level1: str,
    level2: str,
    listwise_vars: list[str] | None = None,
    *,
    col_display_map: dict[str, str] | None = None,
) -> tuple[GroupSplitSummary | None, str | None]:
    """Validate and summarize an independent-samples variable."""
    raw = sub.to_polars()
    df_nn = raw.filter(pl.col(group_col).is_not_null())
    chk_cols = listwise_vars if listwise_vars else [var]
    for chk in chk_cols:
        if df_nn.filter(pl.col(chk).cast(pl.Float64).is_infinite()).height > 0:
            lbl = (col_display_map or {}).get(chk, chk)
            return None, f"Infinity found in '{lbl}'."
    x, y = extract_two_groups(sub, var, group_col, level1, level2, listwise_vars)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return None, f"Number of observations is < 2 in '{disp_var}' after grouping on '{disp_group}'."
    mean1, sd1 = safe_mean_and_std(x, ddof=1)
    mean2, sd2 = safe_mean_and_std(y, ddof=1)
    if not (math.isfinite(sd1) and math.isfinite(sd2)) or (sd1 == 0.0 and sd2 == 0.0):
        return None, f"The variance in '{disp_var}' is equal to 0 after grouping on '{disp_group}'."
    return (
        GroupSplitSummary(
            var=var,
            group_col=group_col,
            level1=level1,
            level2=level2,
            n1=n1,
            n2=n2,
            mean1=mean1,
            mean2=mean2,
            sd1=sd1,
            sd2=sd2,
            se1=sd1 / math.sqrt(n1),
            se2=sd2 / math.sqrt(n2),
        ),
        None,
    )


def extract_one_sample(
    sub: jasp.DatasetView,
    var: str,
    listwise_vars: list[str] | None = None,
) -> np.ndarray:
    raw = sub.to_polars()
    if listwise_vars:
        cols = list(dict.fromkeys(listwise_vars))
        df = raw.select(cols).drop_nulls()
        for col in cols:
            df = df.filter(pl.col(col).cast(pl.Float64).is_finite())
        return df.get_column(var).cast(pl.Float64).to_numpy()
    return (
        raw.select([var])
        .drop_nulls()
        .filter(pl.col(var).cast(pl.Float64).is_finite())
        .get_column(var)
        .cast(pl.Float64)
        .to_numpy()
    )


def check_and_summarize_one_sample(
    sub: jasp.DatasetView,
    var: str,
    disp_var: str,
    listwise_vars: list[str] | None = None,
    *,
    col_display_map: dict[str, str] | None = None,
) -> tuple[OneSampleSummary | None, str | None]:
    raw = sub.to_polars()
    chk_cols = listwise_vars if listwise_vars else [var]
    for chk in chk_cols:
        if raw.filter(pl.col(chk).cast(pl.Float64).is_infinite()).height > 0:
            lbl = (col_display_map or {}).get(chk, chk)
            return None, f"Infinity found in '{lbl}'."
    x = extract_one_sample(sub, var, listwise_vars)
    n = len(x)
    if n < 2:
        return None, f"Number of observations is < 2 in '{disp_var}'."
    mean, sd = safe_mean_and_std(x, ddof=1)
    if not math.isfinite(sd) or sd == 0.0:
        return None, f"The variance in '{disp_var}' is equal to 0."
    return OneSampleSummary(var=var, n=n, mean=mean, sd=sd, se=sd / math.sqrt(n)), None


def extract_paired(
    sub: jasp.DatasetView,
    var1: str,
    var2: str,
    listwise_vars: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = sub.to_polars()
    cols = list(dict.fromkeys(listwise_vars)) if listwise_vars else list(dict.fromkeys([var1, var2]))
    df = raw.select(cols).drop_nulls()
    for col in cols:
        df = df.filter(pl.col(col).cast(pl.Float64).is_finite())
    return (
        df.get_column(var1).cast(pl.Float64).to_numpy(),
        df.get_column(var2).cast(pl.Float64).to_numpy(),
    )


def check_and_summarize_paired(
    sub: jasp.DatasetView,
    var1: str,
    var2: str,
    disp1: str,
    disp2: str,
    listwise_vars: list[str] | None = None,
    *,
    col_display_map: dict[str, str] | None = None,
) -> tuple[PairedSummary | None, str | None]:
    if not var1 or not var2:
        return None, "Please provide another variable."
    if var1 == var2:
        return None, f"Variables {disp1} and {disp2} are the same!"
    raw = sub.to_polars()
    chk_cols = listwise_vars if listwise_vars else [var1, var2]
    for chk in chk_cols:
        if raw.filter(pl.col(chk).cast(pl.Float64).is_infinite()).height > 0:
            lbl = (col_display_map or {}).get(chk, chk)
            return None, f"Infinity found in '{lbl}'."
    x, y = extract_paired(sub, var1, var2, listwise_vars)
    n = len(x)
    if n < 2:
        return None, f"Number of observations is < 2 in '{disp1} - {disp2}'."
    diff = x - y
    mean_diff, sd_diff = safe_mean_and_std(diff, ddof=1)
    if not math.isfinite(sd_diff) or sd_diff == 0.0:
        return None, f"The variance of the difference between '{disp1}' and '{disp2}' is equal to 0."
    mean1, sd1 = safe_mean_and_std(x, ddof=1)
    mean2, sd2 = safe_mean_and_std(y, ddof=1)
    if sd1 > 0.0 and sd2 > 0.0:
        r_raw = float(np.corrcoef(x, y)[0, 1])
        r12 = max(-1.0 + 1e-15, min(1.0 - 1e-15, r_raw)) if math.isfinite(r_raw) else 0.0
    else:
        r12 = 0.0
    return (
        PairedSummary(
            var1=var1,
            var2=var2,
            n=n,
            mean_diff=mean_diff,
            sd_diff=sd_diff,
            se_diff=sd_diff / math.sqrt(n),
            mean1=mean1,
            sd1=sd1,
            se1=sd1 / math.sqrt(n),
            n1=n,
            mean2=mean2,
            sd2=sd2,
            se2=sd2 / math.sqrt(n),
            n2=n,
            r12=r12,
        ),
        None,
    )


def posterior_summary_group_mean(values: np.ndarray, ci_level: float = 0.95) -> dict[str, float | None]:
    """Marginal group-mean posterior summary under Jeffreys prior p(mu, sigma) ~ 1/sigma."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "se": float("nan"), "ci_lower": None, "ci_upper": None}
    mean, sd = safe_mean_and_std(arr, ddof=1)
    if n < 2:
        return {"mean": mean, "sd": float("nan"), "se": float("nan"), "ci_lower": None, "ci_upper": None}
    se = sd / math.sqrt(n)
    if not math.isfinite(se) or se <= 0.0:
        return {"mean": mean, "sd": sd, "se": se, "ci_lower": None, "ci_upper": None}
    hw = float(stats.t.ppf(1.0 - (1.0 - ci_level) / 2.0, df=n - 1)) * se
    return {"mean": mean, "sd": sd, "se": se, "ci_lower": mean - hw, "ci_upper": mean + hw}


# ── Bounds & Prior Dispatch ─────────────────────────────────────────────────


def resolve_classical_bounds(
    equivalence_region: EquivalenceRegion,
    lowerbound: float,
    upperbound: float,
    lower_max: float,
    upper_min: float,
) -> tuple[float, float]:
    if equivalence_region == "lower":
        lo, hi = float("-inf"), float(lower_max)
    elif equivalence_region == "upper":
        lo, hi = float(upper_min), float("inf")
    else:
        lo, hi = float(lowerbound), float(upperbound)
    if math.isnan(lo) or math.isnan(hi) or lo >= hi:
        raise ValueError(f"Equivalence bounds must satisfy lower < upper (got [{lo}, {hi}]).")
    return lo, hi


def resolve_bayesian_bounds(
    alternative: Alternative,
    equivalence_region: EquivalenceRegion,
    lowerbound: float,
    upperbound: float,
    lower_max: float,
    upper_min: float,
    upperbound_greater: float,
    lowerbound_less: float,
) -> tuple[float, float]:
    if alternative == "greater":
        lo, hi = 0.0, float(upperbound_greater)
    elif alternative == "less":
        lo, hi = float(lowerbound_less), 0.0
    elif equivalence_region == "lower":
        lo, hi = float("-inf"), float(lower_max)
    elif equivalence_region == "upper":
        lo, hi = float(upper_min), float("inf")
    else:
        lo, hi = float(lowerbound), float(upperbound)
    if math.isnan(lo) or math.isnan(hi) or lo >= hi:
        raise ValueError(f"Equivalence bounds must satisfy lower < upper (got [{lo}, {hi}]).")
    return lo, hi


def resolve_prior_and_bounds_smd(
    *,
    boundstype: BoundsType,
    lower_raw_or_smd: float,
    upper_raw_or_smd: float,
    sd_val: float,
    effect_size_standardized: EffectSizeStandardized,
    prior_width: float,
    informative_dist: InformativePriorDist,
    inf_cauchy_loc: float,
    inf_cauchy_scale: float,
    inf_normal_mean: float,
    inf_normal_std: float,
    inf_t_loc: float,
    inf_t_scale: float,
    inf_t_df: float,
    raw_dist: InformativePriorDist,
    raw_cauchy_loc: float,
    raw_cauchy_scale: float,
    raw_normal_mean: float,
    raw_normal_std: float,
    raw_t_loc: float,
    raw_t_scale: float,
    raw_t_df: float,
) -> tuple[float, float, PriorSpec]:
    """Convert equivalence interval & prior parameters to the standardized Cohen's d scale."""
    if boundstype == "raw":
        if not math.isfinite(sd_val) or sd_val <= 0.0:
            raise ValueError("Cannot convert raw bounds to standardized scale because SD is 0 or non-finite.")
        lo = lower_raw_or_smd / sd_val if math.isfinite(lower_raw_or_smd) else lower_raw_or_smd
        hi = upper_raw_or_smd / sd_val if math.isfinite(upper_raw_or_smd) else upper_raw_or_smd
        if raw_dist == "cauchy":
            loc_s = raw_cauchy_loc / sd_val
            sc_s = raw_cauchy_scale / sd_val
            prior = PriorSpec(
                prior_type="cauchy",
                location=loc_s,
                scale=sc_s,
                df=1.0,
                label=f"Cauchy({format_smd(loc_s)}, {format_smd(sc_s)})",
            )
        elif raw_dist == "normal":
            loc_s = raw_normal_mean / sd_val
            sc_s = raw_normal_std / sd_val
            prior = PriorSpec(
                prior_type="normal",
                location=loc_s,
                scale=sc_s,
                df=1.0,
                label=f"Normal({format_smd(loc_s)}, {format_smd(sc_s)})",
            )
        else:
            loc_s = raw_t_loc / sd_val
            sc_s = raw_t_scale / sd_val
            prior = PriorSpec(
                prior_type="t",
                location=loc_s,
                scale=sc_s,
                df=float(raw_t_df),
                label=f"t({format_smd(loc_s)}, {format_smd(sc_s)}, df={raw_t_df:g})",
            )
        return lo, hi, prior

    lo, hi = lower_raw_or_smd, upper_raw_or_smd
    if effect_size_standardized == "default":
        return (
            lo,
            hi,
            PriorSpec(
                prior_type="default",
                location=0.0,
                scale=float(prior_width),
                df=1.0,
                label=f"Cauchy(0, {format_smd(prior_width)})",
            ),
        )
    if informative_dist == "cauchy":
        return (
            lo,
            hi,
            PriorSpec(
                prior_type="cauchy",
                location=float(inf_cauchy_loc),
                scale=float(inf_cauchy_scale),
                df=1.0,
                label=f"Cauchy({format_smd(inf_cauchy_loc)}, {format_smd(inf_cauchy_scale)})",
            ),
        )
    if informative_dist == "normal":
        return (
            lo,
            hi,
            PriorSpec(
                prior_type="normal",
                location=float(inf_normal_mean),
                scale=float(inf_normal_std),
                df=1.0,
                label=f"Normal({format_smd(inf_normal_mean)}, {format_smd(inf_normal_std)})",
            ),
        )
    return (
        lo,
        hi,
        PriorSpec(
            prior_type="t",
            location=float(inf_t_loc),
            scale=float(inf_t_scale),
            df=float(inf_t_df),
            label=f"t({format_smd(inf_t_loc)}, {format_smd(inf_t_scale)}, df={inf_t_df:g})",
        ),
    )


def equivalence_bf_header(bf_type: jg.BFType) -> str:
    """Column header for the equivalence Bayes factor table matching JASP conventions."""
    return jbayes.bf_header(bf_type)


# ── Classical Option Models ─────────────────────────────────────────────────


class _ClassicalCommonOptions(jasp.OptionsModel):
    equivalenceRegion: EquivalenceRegion = "region"
    lowerbound: jasp.QmlFloat = -0.05
    upperbound: jasp.QmlFloat = 0.05
    lower_max: jasp.QmlFloat = Field(default=0.05, alias="lower_max")
    upper_min: jasp.QmlFloat = Field(default=-0.05, alias="upper_min")
    boundstype: BoundsType = "raw"
    alpha: jasp.QmlFloat = Field(default=0.05, gt=0.0, lt=0.5)
    descriptives: jasp.QmlBool = False
    equivalenceboundsplot: jasp.QmlBool = False
    missingValues: MissingValues = "excludeAnalysisByAnalysis"
    plotWidth: jasp.QmlInt = Field(default=350, ge=100, le=2000)
    plotHeight: jasp.QmlInt = Field(default=300, ge=100, le=2000)


class EquivalenceIndependentOptions(_ClassicalCommonOptions):
    variables: jasp.QmlVars = Field(default_factory=list)
    groupingVariable: jasp.QmlVar = ""
    tests: ClassicalTestType = "students"


class EquivalencePairedOptions(_ClassicalCommonOptions):
    pairs: jasp.QmlPairs = Field(default_factory=list)


class EquivalenceOneSampleOptions(_ClassicalCommonOptions):
    variables: jasp.QmlVars = Field(default_factory=list)
    mu: jasp.QmlFloat = 0.0


# ── Bayesian Option Models ──────────────────────────────────────────────────


class _BayesianCommonOptions(jasp.OptionsModel):
    alternative: AlternativeQML = "twoSided"
    bayesFactorType: jg.BFType = "BF10"
    boundstype: BoundsType = "cohensD"
    equivalenceRegion: EquivalenceRegion = "region"
    lowerbound: jasp.QmlFloat = -0.05
    upperbound: jasp.QmlFloat = 0.05
    lower_max: jasp.QmlFloat = Field(default=0.05, alias="lower_max")
    upper_min: jasp.QmlFloat = Field(default=-0.05, alias="upper_min")
    upperbound_greater: jasp.QmlFloat = Field(default=0.05, alias="upperbound_greater")
    lowerbound_less: jasp.QmlFloat = Field(default=-0.05, alias="lowerbound_less")
    descriptives: jasp.QmlBool = False
    massPriorPosterior: jasp.QmlBool = False
    priorandposterior: jasp.QmlBool = False
    priorandposteriorAdditionalInfo: jasp.QmlBool = True
    plotSequentialAnalysis: jasp.QmlBool = False
    plotSequentialAnalysisRobustness: jasp.QmlBool = False
    missingValues: MissingValues = "excludeAnalysisByAnalysis"
    effectSizeStandardized: EffectSizeStandardized = "default"
    defaultStandardizedEffectSize: Literal["cauchy"] = "cauchy"
    priorWidth: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    informativeStandardizedEffectSize: InformativePriorDist = "cauchy"
    informativeCauchyLocation: jasp.QmlFloat = 0.0
    informativeCauchyScale: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    informativeNormalMean: jasp.QmlFloat = 0.0
    informativeNormalStd: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    informativeTLocation: jasp.QmlFloat = 0.0
    informativeTScale: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    informativeTDf: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    rawEffectSize: InformativePriorDist = "cauchy"
    rawCauchyLocation: jasp.QmlFloat = 0.0
    rawCauchyScale: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    rawNormalMean: jasp.QmlFloat = 0.0
    rawNormalStd: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    rawTLocation: jasp.QmlFloat = 0.0
    rawTScale: jasp.QmlFloat = Field(default=0.707, gt=0.0)
    rawTDf: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    plotWidth: jasp.QmlInt = Field(default=350, ge=100, le=2000)
    plotHeight: jasp.QmlInt = Field(default=300, ge=100, le=2000)

    @field_validator("alternative", mode="before")
    @classmethod
    def _v_alternative(cls, v: Any) -> str:
        s = jasp.qml.coerce_single_str(v, "twoSided")
        return "twoSided" if s == "two-sided" else s


class EquivalenceBayesianIndependentOptions(_BayesianCommonOptions):
    variables: jasp.QmlVars = Field(default_factory=list)
    groupingVariable: jasp.QmlVar = ""


class EquivalenceBayesianPairedOptions(_BayesianCommonOptions):
    pairs: jasp.QmlPairs = Field(default_factory=list)


class EquivalenceBayesianOneSampleOptions(_BayesianCommonOptions):
    variables: jasp.QmlVars = Field(default_factory=list)
    mu: jasp.QmlFloat = 0.0
