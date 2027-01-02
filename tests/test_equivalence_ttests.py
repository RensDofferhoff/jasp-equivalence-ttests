"""Comprehensive Layer 0–3 + Vega-Lite v6 verification for `jasp-equivalence-ttests`."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import integrate, stats

import jasp
from jasp.cache import LocalDiskCas
from jasp.testing import (
    assert_no_leaked_tokens,
    assert_valid_document,
    assert_valid_module,
    make_dataset,
    make_encoded_dataset,
    run_analysis,
)

from jasp_equivalence_ttests import MODULE
from jasp_stats import noncentral_t_ci_for_d

REPO_ROOT = Path(__file__).resolve().parents[4]
DEBUG_CSV = REPO_ROOT / "Resources" / "Data Sets" / "debug.csv"
ORACLE_PATH = Path(__file__).resolve().parent / "fixtures" / "classic_equivalence_oracle.json"


@pytest.fixture(scope="module")
def debug_ds(tmp_path_factory: pytest.TempPathFactory) -> jasp.Dataset:
    df = pl.read_csv(DEBUG_CSV, null_values=["", "NA", "NaN"])
    dest = tmp_path_factory.mktemp("debug") / "debug.arrow"
    return make_dataset(df, dest)


def _run(analysis_name: str, ds: jasp.Dataset, opts: dict[str, Any], **kwargs: Any) -> Any:
    return run_analysis(MODULE.analyses[analysis_name], ds, opts, **kwargs)


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(ORACLE_PATH.read_text(encoding="utf-8"))


def _nodes_by_id(doc: Any) -> dict[str, Any]:
    return {n.id: n for n in doc.nodes}


def _collect_vl_specs(doc: Any) -> list[tuple[str, dict[str, Any]]]:
    specs: list[tuple[str, dict[str, Any]]] = []
    for node in doc.nodes:
        if getattr(node, "type", None) == "plot" and getattr(node, "kind", None) == "vega_lite":
            specs.append((node.id, node.spec))
    return specs


def _scipy_equivalence_bf(
    t: float,
    n1: int,
    n2: int | None,
    lower: float,
    upper: float,
    prior_type: str,
    location: float,
    scale: float,
    df_prior: float,
    alternative: str,
) -> tuple[float, float, float, float, float]:
    """Independent scipy numerical integration reference for Bayesian equivalence t-test."""
    if n2 is None:
        n_eff = float(n1)
        df_t = float(n1 - 1)
    else:
        n_eff = (n1 * n2) / float(n1 + n2)
        df_t = float(n1 + n2 - 2)
    sqrt_n = math.sqrt(n_eff)

    if prior_type in ("default", "cauchy"):
        loc = 0.0 if prior_type == "default" else location
        dist = stats.cauchy(loc=loc, scale=scale)
    elif prior_type == "t":
        dist = stats.t(df=df_prior, loc=location, scale=scale)
    else:
        dist = stats.norm(loc=location, scale=scale)

    sup_lo = 0.0 if alternative == "greater" else float("-inf")
    sup_hi = 0.0 if alternative == "less" else float("inf")
    eff_lo = max(lower, sup_lo)
    eff_hi = min(upper, sup_hi)

    pr_sup = float(dist.cdf(sup_hi) - dist.cdf(sup_lo))
    pr_in = float(dist.cdf(eff_hi) - dist.cdf(eff_lo)) / pr_sup
    pr_out = 1.0 - pr_in

    def unnorm_post(d: float) -> float:
        return float(stats.nct.pdf(t, df=df_t, nc=sqrt_n * d) * dist.pdf(d))

    po_sup, _ = integrate.quad(unnorm_post, sup_lo, sup_hi, epsabs=1e-11, epsrel=1e-9, limit=200)
    po_in_raw, _ = integrate.quad(unnorm_post, eff_lo, eff_hi, epsabs=1e-11, epsrel=1e-9, limit=200)
    po_in = po_in_raw / po_sup
    po_out = 1.0 - po_in
    bf_in_all = po_in / pr_in
    bf_out_all = po_out / pr_out
    bf_in_out = bf_in_all / bf_out_all
    return pr_in, po_in, bf_in_all, bf_out_all, bf_in_out


# ── Layer 0: Module Validation & Empty States ────────────────────────────────


def test_layer0_valid_module_and_manifest():
    issues = assert_valid_module(MODULE, check_qml_options=True)
    assert issues == [], f"Module validation failed: {issues}"

    manifest_path = (
        MODULE.ui_dir / "jasp-module.json"  # type: ignore[operator]
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["runtime"] == "python"
    assert manifest["package"] == "jasp_equivalence_ttests"
    assert set(manifest["analyses"]) == set(MODULE.analyses.keys())
    assert len(manifest["analyses"]) == 6


@pytest.mark.parametrize(
    "analysis_name,opts",
    [
        ("EquivalenceIndependentSamplesTTest", {"variables": [], "groupingVariable": ""}),
        ("EquivalencePairedSamplesTTest", {"pairs": []}),
        ("EquivalenceOneSampleTTest", {"variables": []}),
        ("EquivalenceBayesianIndependentSamplesTTest", {"variables": [], "groupingVariable": ""}),
        ("EquivalenceBayesianPairedSamplesTTest", {"pairs": []}),
        ("EquivalenceBayesianOneSampleTTest", {"variables": []}),
    ],
)
def test_layer0_empty_state_hints(debug_ds: jasp.Dataset, analysis_name: str, opts: dict[str, Any]):
    res = _run(analysis_name, debug_ds, opts)
    assert_valid_document(res.document)
    assert any(getattr(n, "type", None) == "callout" for n in res.document.nodes)


# ── Layer 1: Classical Numerical Parity ──────────────────────────────────────


def test_classical_independent_matches_oracle(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    ref = oracle["classical_independent"]
    opts = {**ref["options"], "descriptives": True, "equivalenceboundsplot": True}
    res = _run("EquivalenceIndependentSamplesTTest", debug_ds, opts)
    assert_valid_document(res.document)
    nodes = _nodes_by_id(res.document)

    main_rows = nodes["equivalence_ind_main"].rows
    assert len(main_rows) == 3
    for got, exp in zip(main_rows, ref["main"], strict=True):
        assert got["statistic"] == exp["statistic"]
        assert math.isclose(got["t"], exp["t"], rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(got["df"], exp["df"], rel_tol=1e-12)
        assert math.isclose(got["p"], exp["p"], rel_tol=1e-10, abs_tol=1e-10)

    bounds_rows = nodes["equivalence_ind_bounds"].rows
    # Bounds (low, high), Raw CI, and Cohen's d CI (Goulet) match TOSTER / Classic oracle
    for got, exp in zip(bounds_rows, ref["bounds"], strict=True):
        assert got["statistic"] == exp["statistic"]
        assert math.isclose(got["low"], exp["low"], rel_tol=1e-10)
        assert math.isclose(got["high"], exp["high"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["lower"], ref["bounds"][1]["lower"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["upper"], ref["bounds"][1]["upper"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[0]["lower"], ref["bounds"][0]["lower"], rel_tol=1e-8)
    assert math.isclose(bounds_rows[0]["upper"], ref["bounds"][0]["upper"], rel_tol=1e-8)

    desc_rows = nodes["equivalence_ind_descriptives"].rows
    for got, exp in zip(desc_rows, ref["descriptives"], strict=True):
        assert got["level"] == exp["level"]
        assert got["N"] == exp["N"]
        assert math.isclose(got["mean"], exp["mean"], rel_tol=1e-10)
        assert math.isclose(got["sd"], exp["sd"], rel_tol=1e-10)
        assert math.isclose(got["se"], exp["se"], rel_tol=1e-10)

    assert len(_collect_vl_specs(res.document)) == 1


def test_classical_independent_welch_raw_and_asymmetric(debug_ds: jasp.Dataset):
    df = debug_ds.to_polars()
    g0 = df.filter(pl.col("contBinom") == 0)["contNormal"].drop_nulls().to_numpy()
    g1 = df.filter(pl.col("contBinom") == 1)["contNormal"].drop_nulls().to_numpy()
    n1, n2 = len(g0), len(g1)
    v1, v2 = np.var(g0, ddof=1), np.var(g1, ddof=1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    df_w = ((v1 / n1 + v2 / n2) ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
    diff = float(np.mean(g0) - np.mean(g1))

    res = _run(
        "EquivalenceIndependentSamplesTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "groupingVariable": "contBinom",
            "tests": "welchs",
            "boundstype": "raw",
            "lowerbound": -0.2,
            "upperbound": 0.4,
            "alpha": 0.025,
            "equivalenceboundsplot": True,
        },
    )
    assert_valid_document(res.document)
    rows = _nodes_by_id(res.document)["equivalence_ind_main"].rows
    assert math.isclose(rows[0]["df"], df_w, rel_tol=1e-10)
    assert math.isclose(rows[0]["t"], diff / se, rel_tol=1e-10)
    assert math.isclose(rows[1]["t"], (diff - 0.4) / se, rel_tol=1e-10)
    assert math.isclose(rows[1]["p"], stats.t.cdf((diff - 0.4) / se, df_w), rel_tol=1e-10)
    assert math.isclose(rows[2]["t"], (diff - (-0.2)) / se, rel_tol=1e-10)
    assert math.isclose(rows[2]["p"], stats.t.sf((diff - (-0.2)) / se, df_w), rel_tol=1e-10)

    b_rows = _nodes_by_id(res.document)["equivalence_ind_bounds"].rows
    hw = float(stats.t.ppf(0.975, df_w)) * se
    assert math.isclose(b_rows[1]["lower"], diff - hw, rel_tol=1e-10)
    assert math.isclose(b_rows[1]["upper"], diff + hw, rel_tol=1e-10)


def test_classical_paired_matches_oracle(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    ref = oracle["classical_paired"]
    opts = {**ref["options"], "descriptives": True, "equivalenceboundsplot": True}
    res = _run("EquivalencePairedSamplesTTest", debug_ds, opts)
    assert_valid_document(res.document)
    nodes = _nodes_by_id(res.document)

    main_rows = nodes["equivalence_paired_main"].rows
    for got, exp in zip(main_rows, ref["main"], strict=True):
        assert got["statistic"] == exp["statistic"]
        assert math.isclose(got["t"], exp["t"], rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(got["df"], exp["df"], rel_tol=1e-12)
        assert math.isclose(got["p"], exp["p"], rel_tol=1e-10, abs_tol=1e-10)

    bounds_rows = nodes["equivalence_paired_bounds"].rows
    assert math.isclose(bounds_rows[0]["low"], ref["bounds"][0]["low"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[0]["high"], ref["bounds"][0]["high"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["low"], ref["bounds"][1]["low"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["high"], ref["bounds"][1]["high"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["lower"], ref["bounds"][1]["lower"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["upper"], ref["bounds"][1]["upper"], rel_tol=1e-10)

    desc_rows = nodes["equivalence_paired_descriptives"].rows
    for got, exp in zip(desc_rows, ref["descriptives"], strict=True):
        assert got["level"] == exp["level"]
        assert got["N"] == exp["N"]
        assert math.isclose(got["mean"], exp["mean"], rel_tol=1e-10)
        assert math.isclose(got["sd"], exp["sd"], rel_tol=1e-10)


def test_classical_one_sample_matches_oracle_and_nonzero_mu(
    debug_ds: jasp.Dataset, oracle: dict[str, Any], tmp_path: Path
):
    ref = oracle["classical_one_sample"]
    opts = {**ref["options"], "descriptives": True, "equivalenceboundsplot": True}
    res = _run("EquivalenceOneSampleTTest", debug_ds, opts)
    assert_valid_document(res.document)
    nodes = _nodes_by_id(res.document)

    main_rows = nodes["equivalence_one_main"].rows
    for got, exp in zip(main_rows, ref["main"], strict=True):
        assert got["statistic"] == exp["statistic"]
        assert math.isclose(got["t"], exp["t"], rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(got["df"], exp["df"], rel_tol=1e-12)
        assert math.isclose(got["p"], exp["p"], rel_tol=1e-10, abs_tol=1e-10)

    bounds_rows = nodes["equivalence_one_bounds"].rows
    assert math.isclose(bounds_rows[1]["lower"], ref["bounds"][1]["lower"], rel_tol=1e-10)
    assert math.isclose(bounds_rows[1]["upper"], ref["bounds"][1]["upper"], rel_tol=1e-10)

    # Exact upstream regression test: test-equivalenceonesamplettest.R line 30 (mu = 3, raw vs cohensD)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ds_mu = make_dataset(pl.DataFrame({"score": [1.0, 2.0, 3.0, 4.0, 5.0, None]}), tmp_path / "mu.arrow")
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(len(x))
    for btype, lo, hi, exp_raw_bounds in [
        ("raw", 2.5, 3.5, (2.5, 3.5)),
        ("cohensD", -0.5, 0.5, (3.0 - 0.5 * sd, 3.0 + 0.5 * sd)),
    ]:
        r = _run(
            "EquivalenceOneSampleTTest",
            ds_mu,
            {
                "variables": ["score"],
                "mu": 3.0,
                "boundstype": btype,
                "lowerbound": lo,
                "upperbound": hi,
                "descriptives": True,
                "equivalenceboundsplot": True,
            },
        )
        ns = _nodes_by_id(r.document)
        m_rows = ns["equivalence_one_main"].rows
        assert math.isclose(m_rows[0]["t"], 0.0, abs_tol=1e-12)
        assert math.isclose(m_rows[0]["p"], 1.0, abs_tol=1e-12)
        t_lo = (3.0 - exp_raw_bounds[0]) / se
        t_hi = (3.0 - exp_raw_bounds[1]) / se
        assert math.isclose(m_rows[2]["t"], t_lo, rel_tol=1e-12)
        assert math.isclose(m_rows[2]["p"], stats.t.sf(t_lo, 4), rel_tol=1e-12)
        assert math.isclose(m_rows[1]["t"], t_hi, rel_tol=1e-12)
        assert math.isclose(m_rows[1]["p"], stats.t.cdf(t_hi, 4), rel_tol=1e-12)
        raw_b = ns["equivalence_one_bounds"].rows[1]
        assert math.isclose(raw_b["low"], exp_raw_bounds[0], rel_tol=1e-12)
        assert math.isclose(raw_b["high"], exp_raw_bounds[1], rel_tol=1e-12)
        assert math.isclose(raw_b["lower"], 3.0 - float(stats.t.ppf(0.95, 4)) * se, rel_tol=1e-12)
        assert math.isclose(raw_b["upper"], 3.0 + float(stats.t.ppf(0.95, 4)) * se, rel_tol=1e-12)


@pytest.mark.parametrize("region,expected_low_inf,expected_high_inf", [("lower", True, False), ("upper", False, True)])
def test_classical_one_sided_regions(
    debug_ds: jasp.Dataset, region: str, expected_low_inf: bool, expected_high_inf: bool
):
    res = _run(
        "EquivalenceOneSampleTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "equivalenceRegion": region,
            "lower_max": 0.1,
            "upper_min": -0.1,
            "boundstype": "cohensD",
            "equivalenceboundsplot": True,
        },
    )
    assert_valid_document(res.document)
    rows = _nodes_by_id(res.document)["equivalence_one_main"].rows
    if expected_low_inf:
        assert rows[2]["t"] == "Inf"
        assert rows[2]["p"] == 0.0
    if expected_high_inf:
        assert rows[1]["t"] == "-Inf"
        assert rows[1]["p"] == 0.0


def test_missing_values_pairwise_vs_listwise(tmp_path: Path):
    df = pl.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "y": [10.0, None, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "g": ["A", "A", "A", "A", "B", "B", "B", "B"],
        }
    )
    ds = make_dataset(df, tmp_path / "mv.arrow")
    r_pw = _run(
        "EquivalenceIndependentSamplesTTest",
        ds,
        {"variables": ["x", "y"], "groupingVariable": "g", "descriptives": True, "missingValues": "excludeAnalysisByAnalysis"},
    )
    r_lw = _run(
        "EquivalenceIndependentSamplesTTest",
        ds,
        {"variables": ["x", "y"], "groupingVariable": "g", "descriptives": True, "missingValues": "excludeListwise"},
    )
    pw_desc = _nodes_by_id(r_pw.document)["equivalence_ind_descriptives"].rows
    lw_desc = _nodes_by_id(r_lw.document)["equivalence_ind_descriptives"].rows
    assert pw_desc[0]["N"] == 4  # x keeps row with missing y
    assert lw_desc[0]["N"] == 3  # listwise drops row 1 for x too
    assert lw_desc[2]["N"] == 3


# ── Layer 1: Bayesian Numerical Parity ───────────────────────────────────────


def _check_bayes_oracle(nodes: dict[str, Any], main_id: str, mass_id: str, desc_id: str | None, ref: dict[str, Any]):
    m_rows = nodes[main_id].rows
    assert len(m_rows) == 3
    for got, exp in zip(m_rows, ref["main"], strict=True):
        assert got["type"] == exp["type"]
        assert got["statistic"] == exp["statistic"]
        assert math.isclose(got["bf"], exp["bf"], rel_tol=1e-4, abs_tol=1e-7)
        assert got["error"] is None

    ma_rows = nodes[mass_id].rows
    assert len(ma_rows) == 2
    for got, exp in zip(ma_rows, ref["mass"], strict=True):
        assert got["section"] == exp["section"]
        assert math.isclose(got["priorMass"], exp["priorMass"], rel_tol=1e-6, abs_tol=1e-8)
        assert math.isclose(got["posteriorMass"], exp["posteriorMass"], rel_tol=1e-5, abs_tol=1e-7)

    if desc_id is not None and "descriptives" in ref:
        d_rows = nodes[desc_id].rows
        for got, exp in zip(d_rows, ref["descriptives"], strict=True):
            assert got["N"] == exp["N"]
            assert math.isclose(got["mean"], exp["mean"], rel_tol=1e-10)
            assert math.isclose(got["sd"], exp["sd"], rel_tol=1e-10)
            assert math.isclose(got["se"], exp["se"], rel_tol=1e-10)
            assert math.isclose(got["ci_lo"], exp["lowerCI"], rel_tol=1e-8)
            assert math.isclose(got["ci_hi"], exp["upperCI"], rel_tol=1e-8)


def test_bayesian_independent_matches_oracle(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    ref = oracle["bayesian_independent"]
    opts = {
        **ref["options"],
        "descriptives": True,
        "massPriorPosterior": True,
        "priorandposterior": True,
        "plotSequentialAnalysis": True,
        "plotSequentialAnalysisRobustness": True,
    }
    res = _run("EquivalenceBayesianIndependentSamplesTTest", debug_ds, opts)
    assert_valid_document(res.document)
    _check_bayes_oracle(
        _nodes_by_id(res.document),
        "equivalence_bayes_ind_main",
        "equivalence_bayes_ind_mass",
        "equivalence_bayes_ind_descriptives",
        ref,
    )
    assert len(_collect_vl_specs(res.document)) == 2


def test_bayesian_paired_matches_both_oracles(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    for key, with_plots in (("bayesian_paired_1", True), ("bayesian_paired_2", False)):
        ref = oracle[key]
        opts = {
            **ref["options"],
            "descriptives": with_plots,
            "massPriorPosterior": True,
            "priorandposterior": with_plots,
            "plotSequentialAnalysis": with_plots,
            "plotSequentialAnalysisRobustness": with_plots,
        }
        res = _run("EquivalenceBayesianPairedSamplesTTest", debug_ds, opts)
        assert_valid_document(res.document)
        _check_bayes_oracle(
            _nodes_by_id(res.document),
            "equivalence_bayes_paired_main",
            "equivalence_bayes_paired_mass",
            "equivalence_bayes_paired_descriptives" if with_plots else None,
            ref,
        )


def test_bayesian_one_sample_matches_oracle(debug_ds: jasp.Dataset, oracle: dict[str, Any]):
    ref = oracle["bayesian_one_sample"]
    opts = {
        **ref["options"],
        "descriptives": True,
        "massPriorPosterior": True,
        "priorandposterior": True,
        "plotSequentialAnalysis": True,
        "plotSequentialAnalysisRobustness": True,
    }
    res = _run("EquivalenceBayesianOneSampleTTest", debug_ds, opts)
    assert_valid_document(res.document)
    _check_bayes_oracle(
        _nodes_by_id(res.document),
        "equivalence_bayes_one_main",
        "equivalence_bayes_one_mass",
        "equivalence_bayes_one_descriptives",
        ref,
    )
    assert len(_collect_vl_specs(res.document)) == 2


@pytest.mark.parametrize("prior_dist", ["cauchy", "normal", "t"])
def test_bayesian_informative_and_raw_priors_match_scipy(debug_ds: jasp.Dataset, prior_dist: str):
    x = debug_ds.to_polars()["contNormal"].drop_nulls().to_numpy()
    n = len(x)
    sd = float(np.std(x, ddof=1))
    t_val = float(np.mean(x)) / (sd / math.sqrt(n))

    # 1. Informative standardized prior
    opts_inf: dict[str, Any] = {
        "variables": ["contNormal"],
        "boundstype": "cohensD",
        "lowerbound": -0.2,
        "upperbound": 0.15,
        "effectSizeStandardized": "informative",
        "informativeStandardizedEffectSize": prior_dist,
        "informativeCauchyLocation": 0.1,
        "informativeCauchyScale": 0.5,
        "informativeNormalMean": -0.1,
        "informativeNormalStd": 0.4,
        "informativeTLocation": 0.05,
        "informativeTScale": 0.6,
        "informativeTDf": 5.0,
        "massPriorPosterior": True,
        "priorandposterior": True,
        "plotSequentialAnalysis": True,
    }
    res_inf = _run("EquivalenceBayesianOneSampleTTest", debug_ds, opts_inf)
    assert_valid_document(res_inf.document)
    ns_inf = _nodes_by_id(res_inf.document)
    loc = {"cauchy": 0.1, "normal": -0.1, "t": 0.05}[prior_dist]
    sc = {"cauchy": 0.5, "normal": 0.4, "t": 0.6}[prior_dist]
    dfp = 5.0 if prior_dist == "t" else 1.0
    pr_in, po_in, bf_in, bf_out, bf_io = _scipy_equivalence_bf(
        t_val, n, None, -0.2, 0.15, prior_dist, loc, sc, dfp, "two-sided"
    )
    assert math.isclose(ns_inf["equivalence_bayes_one_main"].rows[0]["bf"], bf_in, rel_tol=1e-5)
    assert math.isclose(ns_inf["equivalence_bayes_one_main"].rows[1]["bf"], bf_out, rel_tol=1e-5)
    assert math.isclose(ns_inf["equivalence_bayes_one_main"].rows[2]["bf"], bf_io, rel_tol=1e-5)
    assert math.isclose(ns_inf["equivalence_bayes_one_mass"].rows[0]["priorMass"], pr_in, rel_tol=1e-6)
    assert math.isclose(ns_inf["equivalence_bayes_one_mass"].rows[0]["posteriorMass"], po_in, rel_tol=1e-5)
    # Sequential analysis shows info callout for informative priors
    assert any(getattr(nd, "type", None) == "callout" for nd in res_inf.document.nodes)

    # 2. Raw scale prior (verifies raw->SMD conversion + footnotes + raw prior/posterior plot)
    opts_raw: dict[str, Any] = {
        "variables": ["contNormal"],
        "boundstype": "raw",
        "lowerbound": -0.25,
        "upperbound": 0.25,
        "effectSizeStandardized": "raw",
        "rawEffectSize": prior_dist,
        "rawCauchyLocation": 0.1,
        "rawCauchyScale": 0.7,
        "rawNormalMean": -0.1,
        "rawNormalStd": 0.5,
        "rawTLocation": 0.05,
        "rawTScale": 0.6,
        "rawTDf": 4.0,
        "massPriorPosterior": True,
        "priorandposterior": True,
    }
    res_raw = _run("EquivalenceBayesianOneSampleTTest", debug_ds, opts_raw)
    assert_valid_document(res_raw.document)
    ns_raw = _nodes_by_id(res_raw.document)
    rloc = {"cauchy": 0.1, "normal": -0.1, "t": 0.05}[prior_dist] / sd
    rsc = {"cauchy": 0.7, "normal": 0.5, "t": 0.6}[prior_dist] / sd
    rdfp = 4.0 if prior_dist == "t" else 1.0
    _, _, rbf_in, rbf_out, rbf_io = _scipy_equivalence_bf(
        t_val, n, None, -0.25 / sd, 0.25 / sd, prior_dist, rloc, rsc, rdfp, "two-sided"
    )
    main_tbl = ns_raw["equivalence_bayes_one_main"]
    assert math.isclose(main_tbl.rows[0]["bf"], rbf_in, rel_tol=1e-5)
    assert math.isclose(main_tbl.rows[1]["bf"], rbf_out, rel_tol=1e-5)
    assert math.isclose(main_tbl.rows[2]["bf"], rbf_io, rel_tol=1e-5)
    fn_texts = " ".join(fn.text for fn in main_tbl.footnotes)
    assert "raw scale" in fn_texts and "Cohen's d scale" in fn_texts


@pytest.mark.parametrize(
    "alt,extra,lo_eff,hi_eff",
    [
        ("greater", {"upperbound_greater": 0.25}, 0.0, 0.25),
        ("less", {"lowerbound_less": -0.25}, -0.25, 0.0),
        ("twoSided", {"equivalenceRegion": "lower", "lower_max": 0.1}, float("-inf"), 0.1),
        ("twoSided", {"equivalenceRegion": "upper", "upper_min": -0.1}, -0.1, float("inf")),
    ],
)
def test_bayesian_one_sided_alternatives_and_regions(
    debug_ds: jasp.Dataset, alt: str, extra: dict[str, Any], lo_eff: float, hi_eff: float
):
    x = debug_ds.to_polars()["contNormal"].drop_nulls().to_numpy()
    t_val = float(np.mean(x)) / (float(np.std(x, ddof=1)) / math.sqrt(len(x)))
    res = _run(
        "EquivalenceBayesianOneSampleTTest",
        debug_ds,
        {"variables": ["contNormal"], "alternative": alt, "massPriorPosterior": True, "priorandposterior": True, **extra},
    )
    assert_valid_document(res.document)
    norm_alt = "two-sided" if alt == "twoSided" else alt
    pr_in, po_in, bf_in, bf_out, bf_io = _scipy_equivalence_bf(
        t_val, len(x), None, lo_eff, hi_eff, "default", 0.0, 0.707, 1.0, norm_alt
    )
    ns = _nodes_by_id(res.document)
    assert math.isclose(ns["equivalence_bayes_one_main"].rows[0]["bf"], bf_in, rel_tol=1e-5)
    assert math.isclose(ns["equivalence_bayes_one_main"].rows[1]["bf"], bf_out, rel_tol=1e-5)
    assert math.isclose(ns["equivalence_bayes_one_main"].rows[2]["bf"], bf_io, rel_tol=1e-5)
    assert math.isclose(ns["equivalence_bayes_one_mass"].rows[0]["priorMass"], pr_in, rel_tol=1e-6)
    assert math.isclose(ns["equivalence_bayes_one_mass"].rows[0]["posteriorMass"], po_in, rel_tol=1e-5)


def test_bayesian_bf_type_recoding(debug_ds: jasp.Dataset):
    base = {"variables": ["contNormal"], "groupingVariable": "contBinom"}
    r10 = _nodes_by_id(
        _run("EquivalenceBayesianIndependentSamplesTTest", debug_ds, {**base, "bayesFactorType": "BF10"}).document
    )["equivalence_bayes_ind_main"]
    r01 = _nodes_by_id(
        _run("EquivalenceBayesianIndependentSamplesTTest", debug_ds, {**base, "bayesFactorType": "BF01"}).document
    )["equivalence_bayes_ind_main"]
    rlog = _nodes_by_id(
        _run("EquivalenceBayesianIndependentSamplesTTest", debug_ds, {**base, "bayesFactorType": "LogBF10"}).document
    )["equivalence_bayes_ind_main"]

    assert r10.columns[3].label == "BF₁₀"
    assert r01.columns[3].label == "BF₀₁"
    assert rlog.columns[3].label == "log(BF₁₀)"
    assert r01.rows[0]["type"] == "Overlapping (all vs. inside)"
    assert r01.rows[2]["type"] == "Non-overlapping (outside vs. inside)"
    for i in range(3):
        bf10 = r10.rows[i]["bf"]
        assert math.isclose(r01.rows[i]["bf"], 1.0 / bf10, rel_tol=1e-12)
        assert math.isclose(rlog.rows[i]["bf"], math.log(bf10), rel_tol=1e-12)


def test_bayesian_sequential_excludes_missing_group_row(tmp_path: Path):
    # Upstream regression test: test-equivalencebayesianindependentsamplesttest.R line 33
    ds = make_dataset(
        pl.DataFrame(
            {
                "y": [3.0, 5.0, 6.0, 8.0, 10.0, 11.0, 12.0, 13.0, 1.0],
                "g": ["a", "a", "a", "a", "b", "b", "b", "b", None],
            }
        ),
        tmp_path / "seq_na.arrow",
    )
    res = _run(
        "EquivalenceBayesianIndependentSamplesTTest",
        ds,
        {
            "variables": ["y"],
            "groupingVariable": "g",
            "plotSequentialAnalysis": True,
            "plotSequentialAnalysisRobustness": True,
        },
    )
    assert_valid_document(res.document)
    specs = _collect_vl_specs(res.document)
    assert len(specs) == 1


def test_error_handling_per_variable_and_analysis(tmp_path: Path):
    ds = make_dataset(
        pl.DataFrame(
            {
                "const": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                "has_inf": [1.0, 2.0, float("inf"), 4.0, 5.0, 6.0],
                "ok": [1.0, 2.0, 3.0, 2.5, 3.5, 4.0],
                "g2": ["A", "A", "A", "B", "B", "B"],
                "g3": ["A", "A", "B", "B", "C", "C"],
            }
        ),
        tmp_path / "errs.arrow",
    )
    res = _run(
        "EquivalenceIndependentSamplesTTest",
        ds,
        {"variables": ["const", "has_inf", "ok"], "groupingVariable": "g2", "descriptives": True},
    )
    assert_valid_document(res.document)
    rows = _nodes_by_id(res.document)["equivalence_ind_main"].rows
    assert rows[0]["statistic"] == "NaN"
    assert rows[1]["statistic"] == "NaN"
    assert rows[2]["statistic"] == "T-Test"

    with pytest.raises(ValueError, match="exactly 2 levels"):
        _run(
            "EquivalenceIndependentSamplesTTest",
            ds,
            {"variables": ["ok"], "groupingVariable": "g3"},
        )

    rp = _run(
        "EquivalencePairedSamplesTTest",
        ds,
        {"pairs": [["ok", "ok"], ["ok", "const"]]},
    )
    p_rows = _nodes_by_id(rp.document)["equivalence_paired_main"].rows
    assert p_rows[0]["statistic"] == "NaN"
    assert p_rows[1]["statistic"] == "T-Test"


# ── Layer 2: LocalDiskCas Warm Cache Hits ────────────────────────────────────


def test_layer2_cas_warm_hits(debug_ds: jasp.Dataset, tmp_path: Path):
    cas = LocalDiskCas(tmp_path / "cas")

    # Classical: toggling descriptives & plot reuses cached TOST step
    _run(
        "EquivalenceIndependentSamplesTTest",
        debug_ds,
        {"variables": ["contNormal"], "groupingVariable": "contBinom", "boundstype": "cohensD"},
        cache=cas,
        cas_threshold_ms=0.0,
    )
    warm_cls = _run(
        "EquivalenceIndependentSamplesTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "groupingVariable": "contBinom",
            "boundstype": "cohensD",
            "descriptives": True,
            "equivalenceboundsplot": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert warm_cls.stats.hits >= 1
    assert warm_cls.stats.misses_persisted == 0

    # Bayesian: toggling BF01, descriptives, massPriorPosterior, additionalInfo hits CAS
    _run(
        "EquivalenceBayesianOneSampleTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "bayesFactorType": "BF10",
            "priorandposterior": True,
            "plotSequentialAnalysis": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    warm_bay = _run(
        "EquivalenceBayesianOneSampleTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "bayesFactorType": "BF01",
            "descriptives": True,
            "massPriorPosterior": True,
            "priorandposterior": True,
            "priorandposteriorAdditionalInfo": False,
            "plotSequentialAnalysis": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert warm_bay.stats.hits >= 3
    assert warm_bay.stats.misses_persisted == 0

    # Toggling robustness overlay reuses cached User sequential curve
    warm_rob = _run(
        "EquivalenceBayesianOneSampleTTest",
        debug_ds,
        {
            "variables": ["contNormal"],
            "bayesFactorType": "LogBF10",
            "plotSequentialAnalysis": True,
            "plotSequentialAnalysisRobustness": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert warm_rob.stats.hits >= 2  # BF step + User sequential step


# ── Layer 3: D11 `_end` Encoded Columns, Factor Ordering, QML Envelopes ──────


def test_layer3_d11_encoded_and_qml_envelopes(tmp_path: Path):
    df = pl.DataFrame(
        {
            "Score (A+B)": [1.2, 2.3, 1.8, 2.5, 3.1, 2.9, 1.9, 2.2],
            "국어 점수": [1.0, 2.0, 1.5, 2.4, 3.0, 2.7, 2.0, 2.1],
            "contBinom": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    ds, tok_map = make_encoded_dataset(df, tmp_path / "encoded")
    t_a, t_b, t_g = tok_map["Score (A+B)"], tok_map["국어 점수"], tok_map["contBinom"]

    # Independent (Classical & Bayesian) with QML {types, value} envelopes
    for analysis in ("EquivalenceIndependentSamplesTTest", "EquivalenceBayesianIndependentSamplesTTest"):
        extra = (
            {"descriptives": True, "equivalenceboundsplot": True, "boundstype": "cohensD"}
            if "Bayesian" not in analysis
            else {
                "descriptives": True,
                "massPriorPosterior": True,
                "priorandposterior": True,
                "plotSequentialAnalysis": True,
                "plotSequentialAnalysisRobustness": True,
            }
        )
        res = _run(
            analysis,
            ds,
            {
                "variables": {"types": ["scale", "scale"], "value": [t_a, t_b]},
                "groupingVariable": {"types": ["nominal"], "value": t_g},
                **extra,
            },
        )
        assert_valid_document(res.document)
        assert_no_leaked_tokens(res.document, check_ids=True)

    # Paired (Classical & Bayesian)
    for analysis in ("EquivalencePairedSamplesTTest", "EquivalenceBayesianPairedSamplesTTest"):
        extra = (
            {"descriptives": True, "equivalenceboundsplot": True, "boundstype": "cohensD"}
            if "Bayesian" not in analysis
            else {
                "descriptives": True,
                "massPriorPosterior": True,
                "priorandposterior": True,
                "plotSequentialAnalysis": True,
                "plotSequentialAnalysisRobustness": True,
            }
        )
        res = _run(
            analysis,
            ds,
            {"pairs": {"types": ["scale"], "value": [[t_a, t_b]]}, **extra},
        )
        assert_valid_document(res.document)
        assert_no_leaked_tokens(res.document, check_ids=True)

    # One-Sample (Classical & Bayesian)
    for analysis in ("EquivalenceOneSampleTTest", "EquivalenceBayesianOneSampleTTest"):
        extra = (
            {"descriptives": True, "equivalenceboundsplot": True, "boundstype": "cohensD"}
            if "Bayesian" not in analysis
            else {
                "descriptives": True,
                "massPriorPosterior": True,
                "priorandposterior": True,
                "plotSequentialAnalysis": True,
                "plotSequentialAnalysisRobustness": True,
            }
        )
        res = _run(
            analysis,
            ds,
            {"variables": {"types": ["scale", "scale"], "value": [t_a, t_b]}, **extra},
        )
        assert_valid_document(res.document)
        assert_no_leaked_tokens(res.document, check_ids=True)


def test_layer3_preserves_enum_factor_level_order(tmp_path: Path):
    # "Control" precedes "Alpha" in the Enum definition; must NOT be alphabetically sorted!
    grp_enum = pl.Enum(["Control", "Alpha"])
    df = pl.DataFrame(
        {
            "y": [10.0, 11.0, 12.0, 13.0, 1.0, 2.0, 3.0, 4.0],
            "grp": pl.Series("grp", ["Control", "Control", "Control", "Control", "Alpha", "Alpha", "Alpha", "Alpha"], dtype=grp_enum),
        }
    )
    ds = make_dataset(df, tmp_path / "enum.arrow")
    res = _run(
        "EquivalenceIndependentSamplesTTest",
        ds,
        {"variables": ["y"], "groupingVariable": "grp", "descriptives": True, "boundstype": "raw", "lowerbound": -1.0, "upperbound": 1.0},
    )
    ns = _nodes_by_id(res.document)
    assert [r["level"] for r in ns["equivalence_ind_descriptives"].rows] == ["Control", "Alpha"]
    # Control (mean=11.5) - Alpha (mean=2.5) > 0, so t > 0
    assert ns["equivalence_ind_main"].rows[0]["t"] > 0.0


# ── Layer 4: Node Vega-Lite v6 + vega.parse() Compilation ───────────────────


def test_all_emitted_vegalite_specs_compile_cleanly(debug_ds: jasp.Dataset):
    all_specs: list[tuple[str, dict[str, Any]]] = []
    runs = [
        ("EquivalenceIndependentSamplesTTest", {"variables": ["contNormal"], "groupingVariable": "contBinom", "boundstype": "cohensD", "equivalenceboundsplot": True}),
        ("EquivalenceIndependentSamplesTTest", {"variables": ["contNormal"], "groupingVariable": "contBinom", "boundstype": "raw", "equivalenceRegion": "lower", "lower_max": 0.2, "equivalenceboundsplot": True}),
        ("EquivalencePairedSamplesTTest", {"pairs": [["contNormal", "contGamma"]], "boundstype": "cohensD", "equivalenceboundsplot": True}),
        ("EquivalenceOneSampleTTest", {"variables": ["contGamma"], "mu": 1.0, "boundstype": "raw", "lowerbound": 0.5, "upperbound": 2.5, "equivalenceboundsplot": True}),
        ("EquivalenceOneSampleTTest", {"variables": ["contNormal"], "equivalenceRegion": "upper", "upper_min": -0.2, "boundstype": "cohensD", "equivalenceboundsplot": True}),
        ("EquivalenceBayesianIndependentSamplesTTest", {"variables": ["contNormal"], "groupingVariable": "contBinom", "priorandposterior": True, "priorandposteriorAdditionalInfo": True, "plotSequentialAnalysis": True, "plotSequentialAnalysisRobustness": True, "bayesFactorType": "BF10"}),
        ("EquivalenceBayesianIndependentSamplesTTest", {"variables": ["contNormal"], "groupingVariable": "contBinom", "priorandposterior": True, "priorandposteriorAdditionalInfo": False, "plotSequentialAnalysis": True, "bayesFactorType": "BF01"}),
        ("EquivalenceBayesianPairedSamplesTTest", {"pairs": [["contNormal", "contGamma"]], "lowerbound": -1.5, "upperbound": 0.0, "priorandposterior": True, "plotSequentialAnalysis": True, "bayesFactorType": "LogBF10"}),
        ("EquivalenceBayesianOneSampleTTest", {"variables": ["contNormal"], "boundstype": "raw", "effectSizeStandardized": "raw", "rawEffectSize": "normal", "lowerbound": -0.2, "upperbound": 0.2, "priorandposterior": True}),
    ]
    for name, opts in runs:
        res = _run(name, debug_ds, opts)
        assert_valid_document(res.document)
        for sid, spec in _collect_vl_specs(res.document):
            all_specs.append((f"{name}:{sid}", spec))

    assert len(all_specs) >= 10

    # Locate vega-lite & vega in web/node_modules (VL6 is ESM on Node 22)
    vl_dirs = list((REPO_ROOT / "web" / "node_modules").rglob("node_modules/vega-lite"))
    vega_dirs = list((REPO_ROOT / "web" / "node_modules").rglob("node_modules/vega"))
    if not vl_dirs or not vega_dirs:
        pytest.skip("vega-lite / vega not installed in web/node_modules")
    vl_entry = (vl_dirs[0] / "build" / "index.js").resolve().as_uri()
    vega_entry = (vega_dirs[0] / "build" / "vega.module.js").resolve().as_uri()
    if not Path(vega_dirs[0] / "build" / "vega.module.js").is_file():
        vega_entry = (vega_dirs[0] / "build" / "index.js").resolve().as_uri()
    payload = json.dumps([{"id": sid, "spec": spec} for sid, spec in all_specs])
    js = f"""
import * as vl from {json.dumps(vl_entry)};
import * as vega from {json.dumps(vega_entry)};
let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", chunk => input += chunk);
process.stdin.on("end", () => {{
  const items = JSON.parse(input);
  const errors = [];
  const warnings = [];
  for (const {{ id, spec }} of items) {{
    const logger = {{
      level() {{ return vega.Warn; }},
      warn(...args) {{ warnings.push(`${{id}}: ${{args.join(" ")}}`); }},
      info() {{}},
      debug() {{}},
      error(...args) {{ errors.push(`${{id}}: ${{args.join(" ")}}`); }},
    }};
    try {{
      const compiled = vl.compile(spec, {{ logger }});
      vega.parse(compiled.spec, undefined, {{ logger }});
    }} catch (e) {{
      errors.push(`${{id}}: ${{e && e.stack ? e.stack : e}}`);
    }}
  }}
  console.log(JSON.stringify({{ count: items.length, errors, warnings }}));
  process.exit(errors.length || warnings.length ? 1 : 0);
}});
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"VL6 compile failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    summary = json.loads(proc.stdout)
    assert summary["count"] == len(all_specs)
    assert summary["errors"] == []
    assert summary["warnings"] == []


def test_paired_sequential_plot_exact_paired_bf_and_margin_labels(tmp_path: Path):
    """Correlated paired data uses paired t-stat (not unpaired t_ind) and clean non-colliding sequential labels."""
    rng = np.random.default_rng(42)
    base = rng.normal(50.0, 9.0, size=48)
    post = base + rng.normal(1.0, 3.0, size=48)
    df = pl.DataFrame({"pre": base.tolist(), "post": post.tolist()})
    ds = make_dataset(df, tmp_path / "corr_paired.arrow")

    diff = base - post
    t_paired = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))))
    _, _, exp_in_all, exp_out_all, exp_in_out = _scipy_equivalence_bf(
        t_paired, len(diff), None, -0.4, 0.4, "default", 0.0, 0.707, 1.0, "twoSided"
    )

    for bf_type in ("BF10", "BF01", "LogBF10"):
        res = _run(
            "EquivalenceBayesianPairedSamplesTTest",
            ds,
            {
                "pairs": [["pre", "post"]],
                "alternative": "twoSided",
                "equivalenceRegion": "region",
                "boundstype": "cohensD",
                "lowerbound": -0.4,
                "upperbound": 0.4,
                "effectSizeStandardized": "default",
                "priorWidth": 0.707,
                "bayesFactorType": bf_type,
                "plotSequentialAnalysis": True,
                "plotSequentialAnalysisRobustness": False,
            },
        )
        assert_valid_document(res.document)
        main_rows = _nodes_by_id(res.document)["equivalence_bayes_paired_main"].rows
        if bf_type == "BF10":
            assert math.isclose(main_rows[0]["bf"], exp_in_all, rel_tol=1e-5)
            assert math.isclose(main_rows[1]["bf"], exp_out_all, rel_tol=1e-5)
            assert math.isclose(main_rows[2]["bf"], exp_in_out, rel_tol=1e-5)
        elif bf_type == "BF01":
            assert math.isclose(main_rows[2]["bf"], 1.0 / exp_in_out, rel_tol=1e-5)
        else:
            assert math.isclose(main_rows[2]["bf"], math.log(exp_in_out), rel_tol=1e-5)

        specs = _collect_vl_specs(res.document)
        assert len(specs) == 1
        spec = specs[0][1]
        datasets = spec.get("datasets", {})
        main_panel = spec["vconcat"][1]
        layers = main_panel["layer"]

        # Verify trajectory endpoint matches table BF and evidence labels sit in right margin (outside curve)
        text_layers = [ly for ly in layers if ly.get("mark", {}).get("type") == "text"]
        assert len(text_layers) == 1
        tl = text_layers[0]
        assert tl["encoding"]["x"] == {"value": "width"}
        assert tl["mark"]["align"] == "left"
        assert tl["mark"]["dx"] > 0
        assert not tl["mark"].get("clip", False)

        lbl_rows = datasets[tl["data"]["name"]]
        null_y = 0.0 if bf_type == "LogBF10" else 1.0
        above_lbls = [r["evidence"] for r in lbl_rows if r["y"] > null_y]
        below_lbls = [r["evidence"] for r in lbl_rows if r["y"] < null_y]
        if bf_type == "BF01":
            assert all("H∉" in s for s in above_lbls)
            assert all("H∈" in s for s in below_lbls)
        else:
            assert all("H∈" in s for s in above_lbls)
            assert all("H∉" in s for s in below_lbls)

        line_layers = [ly for ly in layers if ly.get("mark", {}).get("type") == "line"]
        assert len(line_layers) == 1
        line_rows = datasets[line_layers[0]["data"]["name"]]
        assert line_rows[-1]["n"] == 48
        assert math.isclose(line_rows[-1]["y"], main_rows[2]["bf"], rel_tol=1e-5)
        y_ticks = line_layers[0]["encoding"]["y"]["axis"]["values"]
        if bf_type == "LogBF10":
            assert all(abs(t - round(t)) < 1e-9 for t in y_ticks)
            assert 0.0 in y_ticks
        else:
            assert 1.0 in y_ticks
