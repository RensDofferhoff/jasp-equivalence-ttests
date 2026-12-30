# Methods Card: Bayesian Equivalence T-Tests (`jaspEquivalenceTTestsNeo` — All 3 Bayesian Analyses)

> **Tier 2 Analysis Specification** — Maps QML options, raw-to-standardized bound and prior conversions, data preprocessing, per-variable `@jasp.step` caching, tables, Vega-Lite v6 plots, and footnotes across all 3 Bayesian equivalence analyses in `jasp-equivalence-ttests` (`src/jasp_equivalence_ttests/{_common,bayesian,plots}.py`) onto **`jaspBayesCore`** ([Chapter 01: Bayesian T-Tests](../../../../../tmp/jaspbayes-rs/docs/methods/01-ttests.md), Section 3 `Eqs. (3.1)`–`(3.3)`) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md), Sections 1 & 3).

- **Module ID:** `jaspEquivalenceTTestsNeo` (`jasp_equivalence_ttests`)
- **Bayesian Analyses (3):**
  1. `EquivalenceBayesianIndependentSamplesTTest` (`bayesian.py :: equivalence_bayesian_independent`)
  2. `EquivalenceBayesianPairedSamplesTTest` (`bayesian.py :: equivalence_bayesian_paired`)
  3. `EquivalenceBayesianOneSampleTTest` (`bayesian.py :: equivalence_bayesian_one_sample`)
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs.equivalence_ttest_bf`, `ttest_posterior_summary`, `informed_posterior_summary`, `informed_ttest_bf`) — Ch. 01 Eqs. `(1.1)`, `(1.4)`, `(2.1)`–`(2.3)`, `(3.1)`–`(3.3)`; `@method:equivalence-ttest-bf`, `@method:informed-ttest-bf`, `@method:informed-ttest-posterior-summary`.
- **Reference R Implementation:** `jaspEquivalenceTTests` (`bayesianEquivalenceIndependentSamplesTTest.R`, `bayesianEquivalencePairedSamplesTTest.R`, `bayesianEquivalenceOneSampleTTest.R`) + `BayesFactor 0.9.12-4.8` + `stats::integrate`.

---

## 1. Statistical Model, Region-Null Hypotheses & Raw-Scale Conversion

All three analyses test whether the standardized effect size $\delta$ falls inside a user-specified equivalence interval $I = [L_{\mathrm{smd}}, U_{\mathrm{smd}}] \cap A$ versus outside $O = A \setminus I$, where $A$ is the hypothesis support (`twoSided`: $(-\infty, \infty)$; `greater`: $[0, \infty)$; `less`: $(-\infty, 0]$), under the exact noncentral $t$ likelihood with sufficient statistics $(t, n_{\mathrm{eff}}, \nu)$ from Ch. 01 Eq. `(1.1)`:
- **Independent samples:** $t = (\bar{x}_1 - \bar{x}_2) / [s_p \sqrt{1/n_1 + 1/n_2}]$, $n_{\mathrm{eff}} = n_1 n_2 / (n_1 + n_2)$, $\nu = n_1 + n_2 - 2$, reference SD $s_{\mathrm{ref}} = s_p$.
- **Paired samples:** $t = \bar{d} / (s_d / \sqrt{n})$ for $d_i = x_i - y_i$, $n_{\mathrm{eff}} = n$, $\nu = n - 1$, $s_{\mathrm{ref}} = s_d$.
- **One sample:** $t = (\bar{x} - \mu_0) / (s / \sqrt{n})$, $n_{\mathrm{eff}} = n$, $\nu = n - 1$, $s_{\mathrm{ref}} = s$.

### 1.1 Overlapping & Non-Overlapping Equivalence Bayes Factors

`compute_equivalence_bf_step` dispatches directly to `jaspbayes_rs.equivalence_ttest_bf` (`@method:equivalence-ttest-bf`, Ch. 01 Eqs. `(3.1)`–`(3.3)`), evaluating all three JASP equivalence Bayes factors without $1 - P$ catastrophic cancellation (adaptive GK15 log-space quadrature, `eps_rel = 1e-10`):

```math
\mathrm{BF}_{\in\text{ vs all}} = \frac{P(\delta \in I \mid t)}{P(\delta \in I)},
\qquad
\mathrm{BF}_{\notin\text{ vs all}} = \frac{P(\delta \notin I \mid t)}{P(\delta \notin I)},
\qquad
\mathrm{BF}_{\in\text{ vs }\notin} = \frac{P(\delta \in I \mid t) / P(\delta \notin I \mid t)}{P(\delta \in I) / P(\delta \notin I)}.
\tag{1}
```

### 1.2 Raw-Scale Equivalence Bounds & Priors (`resolve_prior_and_bounds_smd`)

When `boundstype = "raw"`, both the raw equivalence bounds $[L_{\mathrm{raw}}, U_{\mathrm{raw}}]$ and the raw-scale prior parameters (Cauchy, Normal, or Student $t$) are converted to the standardized Cohen's $d$ scale using $s_{\mathrm{ref}} > 0$:

```math
L_{\mathrm{smd}} = \frac{L_{\mathrm{raw}}}{s_{\mathrm{ref}}},
\qquad
U_{\mathrm{smd}} = \frac{U_{\mathrm{raw}}}{s_{\mathrm{ref}}},
\qquad
\mu_{\mathrm{smd}} = \frac{\mu_{\mathrm{raw}}}{s_{\mathrm{ref}}},
\qquad
\sigma_{\mathrm{smd}} = \frac{\sigma_{\mathrm{raw}}}{s_{\mathrm{ref}}},
\tag{2}
```

leaving infinite endpoints ($\pm \infty$) untouched and degrees of freedom $\nu_{\mathrm{prior}}$ invariant. For the Prior and Posterior plot in raw mode, the standardized density grid is mapped back via $x_{\mathrm{raw}} = s_{\mathrm{ref}} \delta$ and $p_{\mathrm{raw}}(x) = p_{\mathrm{smd}}(\delta) / s_{\mathrm{ref}}$.

### 1.3 Microscopic Interval Limit (`width <= 1e-9`)

When finite clipped bounds satisfy $0 < U_{\mathrm{eff}} - L_{\mathrm{eff}} \le 10^{-9}$, `_narrow_interval_equivalence_bf` switches to the exact midpoint Savage–Dickey limit at $\delta_{\mathrm{mid}} = \frac{1}{2}(L_{\mathrm{eff}} + U_{\mathrm{eff}})$ using `jaspbayes_rs.informed_ttest_bf` (`@method:informed-ttest-bf`) and `scipy.stats.nct.logpdf`, avoiding quadrature underflow on sub-nanometer intervals.

---

## 2. QML Option Mapping & Defaults

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `variables`, `groupingVariable` / `pairs` / `mu` | `variables`, `groupingVariable` / `pairs` / `mu` | `[]`, `""` / `[]` / `0.0` | Dependent variables, 2-level grouping factor (Independent), variable pairs (Paired), or null test value $\mu_0$ (One-Sample). |
| `alternative` | `alternative` | `"twoSided"` | `"twoSided"`, `"greater"` ($I = [0, U_{>}]$), or `"less"` ($I = [L_{<}, 0]$). |
| `bayesFactorType` | `bayesFactorType` | `"BF10"` | `"BF10"`, `"BF01"`, or `"LogBF10"`. Under `"BF01"`, row descriptions invert (`all vs. inside`, `all vs. outside`, `outside vs. inside`) and BFs invert outside CAS. |
| `boundstype` | `boundstype` | `"cohensD"` | `"cohensD"` (standardized $\delta$) or `"raw"` (applies Eq. `(2)` using $s_{\mathrm{ref}}$). |
| `equivalenceRegion` | `equivalenceRegion` | `"region"` | Used when `alternative == "twoSided"`: `"region"` ($[L, U]$), `"lower"` ($(-\infty, L_{\max}]$), or `"upper"` ($[U_{\min}, \infty)$). |
| `lowerbound`, `upperbound`, `lower_max`, `upper_min`, `upperbound_greater`, `lowerbound_less` | Same field names | `-0.05`, `0.05`, `0.05`, `-0.05`, `0.05`, `-0.05` | Equivalence interval bounds (`resolve_bayesian_bounds`); enforces $L < U$ strictly. |
| `effectSizeStandardized`, `priorWidth` | `effectSizeStandardized`, `priorWidth` | `"default"`, `0.707` | `"default"` $\to$ JZS $\mathrm{Cauchy}(0, r)$ ($r > 0$); `"informative"` $\to$ Cauchy / Normal / Student $t$ on Cohen's $d$ scale. |
| `informativeStandardizedEffectSize` + `informative{Cauchy,Normal,T}*` | Same field names | `"cauchy"`, loc `0.0`, scale `0.707`, df `1.0` | Standardized informative prior hyperparameters (Ch. 01 Eq. `(2.1)`). |
| `rawEffectSize` + `raw{Cauchy,Normal,T}*` | Same field names | `"cauchy"`, loc `0.0`, scale `0.707`, df `1.0` | Raw-scale prior hyperparameters transformed via Eq. `(2)` when `boundstype == "raw"`. |
| `descriptives`, `massPriorPosterior` | `descriptives`, `massPriorPosterior` | `False`, `False` | Emit Descriptives table (with 95% Jeffreys group-mean CrIs) and Prior & Posterior Mass table ($P(\delta \in I)$, $P(\delta \notin I)$). |
| `priorandposterior`, `priorandposteriorAdditionalInfo` | `priorandposterior{,AdditionalInfo}` | `False`, `True` | Theme-free Vega-Lite v6 prior/posterior density plot with shaded equivalence region, 95% CrI whisker, and $H_{\in}$ vs. $H_{\notin}$ pizza wheel. |
| `plotSequentialAnalysis`, `plotSequentialAnalysisRobustness` | `plotSequentialAnalysis{,Robustness}` | `False`, `False` | Cumulative $\mathrm{BF}_{\in\text{ vs }\notin}$ trajectory (`jasp_bayes.run_sequential_bf`) with optional Wide ($r = 1$) and Ultrawide ($r = \sqrt{2}$) overlays. |
| `missingValues` | `missingValues` | `"excludeAnalysisByAnalysis"` | `"excludeAnalysisByAnalysis"` (per-variable / per-pair) vs. `"excludeListwise"` across all selected variables. |
| `plotWidth`, `plotHeight` | `plotWidth`, `plotHeight` | `350`, `300` | Plot dimensions clamped to `[100, 2000]` (minimum width `420` for prior/posterior and sequential plots). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & `@jasp.step` Caching

1. **Factor-level ordering:** `ordered_levels` extracts grouping levels strictly via `jasp.factor_levels(...)` (preserving Arrow `pl.Enum` / Categorical order without alphabetical sorting) and requires **exactly 2 levels** (`level1`, `level2`), computing `level1 - level2`.
2. **Per-variable validation & error isolation:**
   - Rejects `±Inf` values (`Infinity found in '...'`), sample sizes $< 2$ per group/variable/pair, identical paired variables, and zero variance (`sd == 0` or `sd1 == sd2 == 0`).
   - Invalid variables/pairs emit a `NaN` placeholder row with a targeted cell footnote rather than aborting sibling variables.
   - All node and footnote IDs sanitize D11 `_end` tokens via `safe_slug` (`jasp.slug_node_id`), and display names decode via `data.display_name(...)`.
3. **Sequential analysis guardrails:** Only supported for default standardized Cauchy priors (`effectSizeStandardized == "default"` and `boundstype == "cohensD"`), emitting an informative callout otherwise or when the final $\mathrm{BF}_{\in\text{ vs }\notin}$ is `0` or non-finite. Uses `jasp_bayes.run_sequential_bf(..., min_n = 1, max_points = 200, dense_prefix = 40, on_error_bf = 1.0)` (`WORKFLOWS.md` Section 3).
4. **Granular `@jasp.step(cache="auto")` boundaries:** All four compute steps (`compute_equivalence_bf_step`, `compute_equivalence_posterior_curve_step`, `compute_sequential_ind_step`, `compute_sequential_one_or_paired_step`) run **per variable / per pair** outside the analysis loop on per-item projected views (`data.select([var, group])` when analysis-by-analysis). Switching `bayesFactorType` or toggling tables/plots hits CAS instantaneously.

---

## 4. Tables, Plots & Auxiliary Formulas

- **Main Equivalence Table (`equivalence_bayes_{ind,paired,one}_main`):** Emits 3 rows per variable/pair — `Overlapping (inside vs. all)` ($\delta \in I$ vs. $H_1$), `Overlapping (outside vs. all)` ($\delta \notin I$ vs. $H_1$), and `Non-overlapping (inside vs. outside)` ($\delta \in I$ vs. $\delta \notin I$) — plus blank `error %` (`None`, deterministic quadrature) and table/row footnotes reporting the equivalence interval $I$ (and its standardized Cohen's $d$ equivalent and converted prior when `boundstype = "raw"`), the directional alternative, and the `jaspbayes-rs` tolerance (`1e-10`).
- **Descriptives Table (`equivalence_bayes_*_descriptives`):** Reports `N`, `Mean`, `SD`, `SE`, and exact marginal 95% credible intervals under Jeffreys prior $p(\mu, \sigma) \propto 1/\sigma$ (`posterior_summary_group_mean`): $\bar{x} \pm t_{n-1, 0.975} (s / \sqrt{n})$.
- **Prior and Posterior Mass Table (`equivalence_bayes_*_mass`):** Reports $P(\delta \in I)$, $P(\delta \in I \mid \text{data})$, $P(\delta \notin I)$, and $P(\delta \notin I \mid \text{data})$.
- **Vega-Lite v6 Plots (`plots.py`):**
  - `equivalence_prior_posterior_plot`: Renders dashed Prior and solid Posterior curves (`compute_equivalence_posterior_curve_step` combining 250-point `jaspbayes_rs` posterior grids with padded prior tails), shaded areas under both curves on $[L, U]$, dashed equivalence boundary rules, optional 95% CrI whisker + median dot, and a header summary with $\mathrm{BF}_{\in\notin}$ / $\mathrm{BF}_{\notin\in}$, $P(\delta \in I)$ shift, and $H_{\in}$ vs. $H_{\notin}$ pizza wheel (`clip = True`).
  - `equivalence_sequential_plot`: Plots cumulative $\mathrm{BF}_{\in\notin}$ (or $\mathrm{BF}_{\notin\in}$ / $\log \mathrm{BF}_{\in\notin}$, automatically falling back to linear $\log \mathrm{BF}_{\in\notin}$ if any point overflows/underflows to `0` or `Inf`) with Jeffreys evidence bands, optional Wide/Ultrawide robustness curves, and final-step pizza header.

---

## 5. Known Differences vs. `jaspEquivalenceTTests` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspEquivalenceTTests` R (`BayesFactor 0.9.12-4.8` + `stats::integrate`) | NEO `jasp-equivalence-ttests` + `jaspBayesCore` |
|---|---|---|
| **Tail stability at large $\lvert t \rvert$** | Subtracting posterior CDFs from $1$ ($1 - P(\delta \in I \mid t)$) loses all precision or underflows to `0` / `NaN` when $\lvert t \rvert \ge 8$. | Integrates $\ln Z_I$ and $\ln Z_O$ separately in log space (`@method:equivalence-ttest-bf`, Ch. 01 Eqs. `(3.1)`–`(3.3)`), remaining accurate even when $P(\delta \in I \mid t) < 10^{-14}$. |
| **Microscopic equivalence intervals** | `stats::integrate` over intervals of width $\le 10^{-9}$ can return `0` or integration errors. | `_narrow_interval_equivalence_bf` evaluates the exact midpoint Savage–Dickey limit cleanly without collapsing to `0/0`. |
| **Sequential computation speed & capping** | Re-evaluates R `metaBMA` / `BayesFactor` at every prefix $k = 1 \dots N$, slowing down dramatically for large $N$. | Evaluates pure-Rust `equivalence_ttest_bf` at dense early prefixes ($1 \dots 40$) plus evenly spaced checkpoints up to `max_points = 200` with per-variable CAS caching. |
| **Error % column** | Reports `stats::integrate` estimated relative error (or `NA`). | Emits blank `None` cells for `error %` with a table footnote documenting deterministic `jaspbayes-rs` quadrature at relative tolerance $10^{-10}$. |
