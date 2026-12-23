# jasp-equivalence-ttests

Classical (TOST) and Bayesian Equivalence T-Tests module (`jaspEquivalenceTTestsNeo`) for NEO JASP.

Implements all 6 analyses from Classic JASP's `jaspEquivalenceTTests`:
- `EquivalenceIndependentSamplesTTest` (Student & Welch TOST)
- `EquivalencePairedSamplesTTest` (Paired TOST)
- `EquivalenceOneSampleTTest` (One-Sample TOST)
- `EquivalenceBayesianIndependentSamplesTTest`
- `EquivalenceBayesianPairedSamplesTTest`
- `EquivalenceBayesianOneSampleTTest`

## Statistical Stack
- Classical TOST: `numpy` + `scipy.stats` + `jasp-stats` (`noncentral_t_ci_for_d`, `t_ci`)
- Bayesian Equivalence T-Tests: pure-Rust `jaspbayes_rs.equivalence_ttest_bf`, `jaspbayes_rs.ttest_posterior_summary`, `jaspbayes_rs.informed_posterior_summary` + `jasp-bayes` (`run_sequential_bf`)
- Plotting: theme-free Altair / Vega-Lite v6 (`jasp-graphs` + module-local equivalence region/bounds overlays)
