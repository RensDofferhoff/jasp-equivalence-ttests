"""NEO JASP Python Equivalence T-Tests module (`jaspEquivalenceTTestsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .bayesian import (
    EquivalenceBayesianIndependentOptions,
    EquivalenceBayesianOneSampleOptions,
    EquivalenceBayesianPairedOptions,
    equivalence_bayesian_independent,
    equivalence_bayesian_one_sample,
    equivalence_bayesian_paired,
)
from .classical import (
    EquivalenceIndependentOptions,
    EquivalenceOneSampleOptions,
    EquivalencePairedOptions,
    equivalence_independent,
    equivalence_one_sample,
    equivalence_paired,
)

_UI_DIR = Path(str(files("jasp_equivalence_ttests") / "jaspEquivalenceTTestsNeo"))

MODULE = jasp.JaspModule(
    name="jaspEquivalenceTTestsNeo",
    version="0.1.0",
    analyses={
        "EquivalenceIndependentSamplesTTest": equivalence_independent,
        "EquivalencePairedSamplesTTest": equivalence_paired,
        "EquivalenceOneSampleTTest": equivalence_one_sample,
        "EquivalenceBayesianIndependentSamplesTTest": equivalence_bayesian_independent,
        "EquivalenceBayesianPairedSamplesTTest": equivalence_bayesian_paired,
        "EquivalenceBayesianOneSampleTTest": equivalence_bayesian_one_sample,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "EquivalenceBayesianIndependentOptions",
    "EquivalenceBayesianOneSampleOptions",
    "EquivalenceBayesianPairedOptions",
    "EquivalenceIndependentOptions",
    "EquivalenceOneSampleOptions",
    "EquivalencePairedOptions",
    "equivalence_bayesian_independent",
    "equivalence_bayesian_one_sample",
    "equivalence_bayesian_paired",
    "equivalence_independent",
    "equivalence_one_sample",
    "equivalence_paired",
]
