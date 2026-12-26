"""Regression tests for extreme raw-bound scales in `jasp_equivalence_ttests`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

import jasp.testing as jt
import jasp_equivalence_ttests as jet


def test_bayesian_equivalence_one_sample_raw_bounds_on_wide_scale_no_panic(tmp_path: Path) -> None:
    """Raw equivalence bounds on ~1e99 data produce microscopic standardized width and must not panic."""
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 5e99, size=60)
    ds = jt.make_dataset(pl.DataFrame({"wide": x}), tmp_path / "eq_wide.arrow")

    out = jt.run_analysis(
        jet.MODULE.analyses["EquivalenceBayesianOneSampleTTest"],
        ds,
        {
            "variables": ["wide"],
            "boundstype": "raw",
            "lowerbound": -0.05,
            "upperbound": 0.05,
            "massPriorPosterior": True,
        },
    )
    jt.assert_valid_document(out.document)
    main_tbl = next(n for n in out.document.nodes if getattr(n, "id", "") == "equivalence_bayes_one_main")
    assert main_tbl.rows
    for row in main_tbl.rows:
        bf = row.get("bf")
        if bf is not None:
            assert math.isfinite(float(bf)) and float(bf) > 0.0
