# Methods Card: Classical Equivalence T-Tests (`jaspEquivalenceTTestsNeo` — All 3 Classical TOST Analyses)

> **Tier 2 Analysis Specification** — Maps JASP UI options, raw-to-standardized equivalence bound conversions, Student and Welch Two One-Sided Tests (TOST), exact noncentral $t$ effect-size CIs, preprocessing, tables, plots, and footnotes across all 3 classical equivalence analyses in `jasp-equivalence-ttests` (`src/jasp_equivalence_ttests/{classical.py, _common.py, plots.py}`) onto the primitives in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)).

- **Analysis ID(s):** `EquivalenceIndependentSamplesTTest`, `EquivalencePairedSamplesTTest`, `EquivalenceOneSampleTTest`
- **Source:** `python/modules/jasp-equivalence-ttests/src/jasp_equivalence_ttests/{classical.py, _common.py, plots.py}`
- **Core `jasp-stats` Primitives:** `safe_mean_and_std`, `t_ci`, `noncentral_t_ci_for_d` ([Ch. 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md))
- **Reference R Implementation:** `jaspEquivalenceTTests` (`equivalenceIndependentSamplesTTest.R`, `equivalencePairedSamplesTTest.R`, `equivalenceOneSampleTTest.R`) + `TOSTER` (`dataTOSTtwo`, `dataTOSTpaired`, `dataTOSTone`) + `stats::t.test`

---

## 1. Statistical Models, Test Statistics & Formulas

All three analyses perform Schuirmann's (1987) Two One-Sided Tests (TOST) procedure alongside the standard two-sided null-hypothesis significance test (NHST) at significance level $\alpha \in (0, 0.5)$, corresponding to a $100(1 - 2\alpha)$% equivalence confidence interval (default 90% CI for $\alpha = 0.05$).

### 1.1 Reference Standard Deviation, Standard Error, Degrees of Freedom & Scale Factor

| Analysis (`compute_tost_*`) | Estimator $\hat{\theta}$ | Reference SD $s_{\mathrm{ref}}$ | Standard Error $\mathrm{SE}$ | Degrees of Freedom $\nu$ | Scale Factor $c$ for $d = t_0 c$ |
|---|---|---|---|---|---|
| **Independent — Student** (`tests = "students"`) | $\bar{x}_1 - \bar{x}_2$ | $s_p = s_{\max}\sqrt{\frac{(n_1 - 1)u_1^2 + (n_2 - 1)u_2^2}{n_1 + n_2 - 2}}$ | $s_p\sqrt{\frac{1}{n_1} + \frac{1}{n_2}}$ | $n_1 + n_2 - 2$ | $\sqrt{\frac{1}{n_1} + \frac{1}{n_2}}$ |
| **Independent — Welch** (`tests = "welchs"`) | $\bar{x}_1 - \bar{x}_2$ | $s_{\max}\sqrt{\frac{u_1^2 + u_2^2}{2}}$ | $s_{\max}\sqrt{\frac{u_1^2}{n_1} + \frac{u_2^2}{n_2}}$ | $\dfrac{(s_{1n} + s_{2n})^2}{\frac{s_{1n}^2}{n_1 - 1} + \frac{s_{2n}^2}{n_2 - 1}}$ | $\dfrac{\mathrm{SE}}{s_{\mathrm{ref}}}$ |
| **Paired** (`compute_tost_paired`) | $\bar{d} = \overline{x - y}$ | $s_d$ | $\dfrac{s_d}{\sqrt{n}}$ | $n - 1$ | $\dfrac{1}{\sqrt{n}}$ |
| **One Sample** (`compute_tost_one_sample`) | $\bar{x} - \mu_0$ (CI centered at $\bar{x}$) | $s$ | $\dfrac{s}{\sqrt{n}}$ | $n - 1$ | $\dfrac{1}{\sqrt{n}}$ |

Here $s_{\max} = \max(\lvert s_1 \rvert, \lvert s_2 \rvert)$, $u_g = s_g / s_{\max}$, and $s_{gn} = u_g^2 / n_g$, preventing floating-point overflow or underflow at extreme magnitudes.

### 1.2 Equivalence Bounds Resolution & Scale Conversion

`resolve_classical_bounds` maps `equivalenceRegion` onto the interval $[L, U]$ (enforcing finite or infinite bounds satisfying $L < U$):
- `"region"`: $[L, U] = [L_{\mathrm{user}}, U_{\mathrm{user}}]$ (`lowerbound`, `upperbound`);
- `"lower"`: $[L, U] = (-\infty, L_{\max}]$ (`lower_max`, one-sided non-superiority);
- `"upper"`: $[L, U] = [U_{\min}, +\infty)$ (`upper_min`, one-sided non-inferiority).

Conversion between raw bounds $[L_{\mathrm{raw}}, U_{\mathrm{raw}}]$ and standardized Cohen's $d$ bounds $[L_d, U_d]$ preserves $\pm\infty$ endpoints and follows `TOSTER` conventions:

- **Independent & Paired (`compute_tost_independent`, `compute_tost_paired`):** Raw bounds are specified on the **difference scale** ($\mu_1 - \mu_2$ or $\mu_d$):
```math
\text{raw} \to d:\quad L_d = \frac{L_{\mathrm{raw}}}{s_{\mathrm{ref}}},\quad U_d = \frac{U_{\mathrm{raw}}}{s_{\mathrm{ref}}};
\qquad
d \to \text{raw}:\quad L_{\mathrm{raw}} = L_d\, s_{\mathrm{ref}},\quad U_{\mathrm{raw}} = U_d\, s_{\mathrm{ref}}.
\tag{1}
```
- **One Sample (`compute_tost_one_sample`):** Matching `TOSTER::dataTOSTone` and `jaspEquivalenceTTests`, **raw bounds are absolute population mean values** whereas **Cohen's $d$ bounds are standardized distances from $\mu_0$**:
```math
\text{raw} \to d:\quad L_d = \frac{L_{\mathrm{raw}} - \mu_0}{s},\quad U_d = \frac{U_{\mathrm{raw}} - \mu_0}{s};
\qquad
d \to \text{raw}:\quad L_{\mathrm{raw}} = \mu_0 + L_d\, s,\quad U_{\mathrm{raw}} = \mu_0 + U_d\, s.
\tag{2}
```

### 1.3 Two-Sided NHST, TOST Statistics & $100(1 - 2\alpha)$% Confidence Intervals (`_finish_tost`)

Let $\Delta_{\mathrm{test}} = \bar{x}_1 - \bar{x}_2$ (Independent), $\bar{d}$ (Paired), or $\bar{x} - \mu_0$ (One-Sample; equivalently $\bar{x}$ against absolute bounds $L_{\mathrm{raw}}, U_{\mathrm{raw}}$). The three reported test rows are:

```math
t_0 = \frac{\Delta_{\mathrm{test}}}{\mathrm{SE}},
\qquad
p_0 = 2 S_{t,\nu}(\lvert t_0 \rvert),
\tag{3}
```

```math
t_{\mathrm{upper}} =
\begin{cases}
-\infty, & U_{\mathrm{raw}} = +\infty, \\[4pt]
\dfrac{\Delta_{\mathrm{test}} - U_{\mathrm{test}}}{\mathrm{SE}}, & U_{\mathrm{raw}} < +\infty,
\end{cases}
\qquad
p_{\mathrm{upper}} =
\begin{cases}
0, & U_{\mathrm{raw}} = +\infty, \\[4pt]
F_{t,\nu}(t_{\mathrm{upper}}), & U_{\mathrm{raw}} < +\infty,
\end{cases}
\tag{4}
```

```math
t_{\mathrm{lower}} =
\begin{cases}
+\infty, & L_{\mathrm{raw}} = -\infty, \\[4pt]
\dfrac{\Delta_{\mathrm{test}} - L_{\mathrm{test}}}{\mathrm{SE}}, & L_{\mathrm{raw}} > -\infty,
\end{cases}
\qquad
p_{\mathrm{lower}} =
\begin{cases}
0, & L_{\mathrm{raw}} = -\infty, \\[4pt]
S_{t,\nu}(t_{\mathrm{lower}}), & L_{\mathrm{raw}} > -\infty.
\end{cases}
\tag{5}
```

Equivalence is concluded at level $\alpha$ when $\max(p_{\mathrm{upper}}, p_{\mathrm{lower}}) < \alpha$, which is algebraically equivalent to the two-sided $100(1 - 2\alpha)$% raw CI (`t_ci`) lying strictly inside $[L_{\mathrm{raw}}, U_{\mathrm{raw}}]$:

```math
\mathrm{CI}_{1 - 2\alpha,\mathrm{raw}} = \hat{\theta}_{\mathrm{raw}} \pm t_{1 - \alpha,\,\nu}\,\mathrm{SE},
\qquad
\hat{d} = t_0 \cdot c,
\tag{6}
```

where $\hat{\theta}_{\mathrm{raw}}$ is $\bar{x}_1 - \bar{x}_2$ (Independent), $\bar{d}$ (Paired), or the sample mean $\bar{x}$ (One-Sample). The Cohen's $d$ equivalence CI at level $1 - 2\alpha$ is computed by **exact noncentral $t$ inversion** (`noncentral_t_ci_for_d(t_0, df, c, 1 - 2 * alpha, "two-sided")`).

---

## 2. QML Option Mapping & Defaults

All three option models (`EquivalenceIndependentOptions`, `EquivalencePairedOptions`, `EquivalenceOneSampleOptions`) inherit from `_ClassicalCommonOptions`.

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `variables` *(Ind., One-Sample)* | `variables` | `[]` | Dependent variable(s); each runs in its own cached `@jasp.step`. |
| `groupingVariable` *(Ind.)* | `groupingVariable` | `""` | 2-level grouping factor; Group 1 minus Group 2 via `ordered_levels`. |
| `tests` *(Ind.)* | `tests` | `"students"` | `"students"` (pooled Student TOST) or `"welchs"` (Welch–Satterthwaite TOST). |
| `pairs` *(Paired)* | `pairs` | `[]` | List of `(var1, var2)` variable pairs; difference `var1 - var2`. |
| `mu` *(One-Sample)* | `mu` | `0.0` | Null population mean $\mu_0$ for NHST and origin of standardized Cohen's $d$ bounds. |
| `equivalenceRegion` | `equivalenceRegion` | `"region"` | `"region"` ($[L, U]$), `"lower"` ($(-\infty, L_{\max}]$), or `"upper"` ($[U_{\min}, \infty)$). |
| `lowerbound`, `upperbound` | `lowerbound`, `upperbound` | `-0.05`, `0.05` | Two-sided equivalence bounds used when `equivalenceRegion = "region"`. |
| `lower_max`, `upper_min` | `lower_max`, `upper_min` | `0.05`, `-0.05` | One-sided equivalence bounds used when `equivalenceRegion = "lower"` or `"upper"`. |
| `boundstype` | `boundstype` | `"raw"` | `"raw"` (raw difference or raw mean in One-Sample) or `"cohensD"` (standardized Cohen's $d$). |
| `alpha` | `alpha` | `0.05` | Nominal TOST error rate ($0 < \alpha < 0.5$); sets the equivalence CI level to $1 - 2\alpha$ (`90%` default). |
| `descriptives` | `descriptives` | `False` | Emits `Descriptives` table (`N`, `Mean`, `SD`, `SE`). |
| `equivalenceboundsplot` | `equivalenceboundsplot` | `False` | Emits per-variable / per-pair Vega-Lite v6 Equivalence Bounds Plot (`equivalence_bounds_plot`). |
| `missingValues` | `missingValues` | `"excludeAnalysisByAnalysis"` | `"excludeAnalysisByAnalysis"` (per-variable / per-pair complete cases) or `"excludeListwise"` across all selected variables (when $> 1$ variable, or $> 2$ unique variables in Paired). |
| `plotWidth`, `plotHeight` | `plotWidth`, `plotHeight` | `350`, `300` | Dimensions in pixels (`100 <= v <= 2000`) for Equivalence Bounds Plots. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Factor-level ordering (`ordered_levels`):** Uses `jasp.factor_levels(raw.get_column(group_col))` (preserving Arrow `pl.Enum` / Categorical order, never alphabetically sorting) and raises `ValueError` if distinct levels $\neq 2$.
2. **Bounds validation (`resolve_classical_bounds`):** Rejects `NaN` bounds or $L \ge U$ immediately with `ValueError`.
3. **Per-variable / per-pair validation & error isolation (`check_and_summarize_*`):**
   - Rejects `±Inf` (`"Infinity found in '...'."`), $n < 2$ per group/variable/pair, identical paired variables (`var1 == var2`), and zero variance (`sd == 0` or `sd1 == sd2 == 0` or zero Welch/Student SE).
   - Failed variables/pairs emit a single `NaN` placeholder row with targeted cell footnotes in the main, bounds, and descriptives tables without aborting sibling variables.
   - In Paired `Descriptives`, each unique variable in `valid_pairs` is summarized via `extract_one_sample` (listwise if `excludeListwise` and $> 2$ unique variables, else all finite observations of that variable).
4. **D11 token safety:** Display text uses `data.display_name(...)`; every node and footnote ID is sanitized through `safe_slug` (`jasp.slug_node_id`).
5. **Granular `@jasp.step(cache="auto")` caching:** `compute_tost_independent`, `compute_tost_paired`, and `compute_tost_one_sample` execute **per variable / per pair** on compact sufficient-statistic summary objects (`GroupSplitSummary`, `PairedSummary`, `OneSampleSummary`) after per-item column projection `data.select(...)`.

---

## 4. Output Tables, Plots, Effect Sizes & Footnotes

- **Main TOST Table (`equivalence_{ind,paired,one}_main`):** Three rows per valid variable/pair: `T-Test` (two-sided NHST), `Upper bound`, and `Lower bound`, with columns `[variable (or variable1 / separator / variable2), Statistic, t, df, p]`.
  - **Footnotes:** Test type and group contrast (`Student`/`Welch`, `level1 - level2`, Independent); null mean $\mu_0$ (One-Sample); and exact equivalence region summary (`_region_footnote`).
- **Equivalence Bounds Table (`equivalence_{ind,paired,one}_bounds`):** Two rows per variable/pair (`Cohen's d` and `Raw`), with columns `[variable(s), Bounds type / Statistic, Low, High, Lower, Upper]` under overtitle `<100*(1-2*alpha)>% Confidence Interval`. Includes footnote noting exact noncentral $t$ inversion for Cohen's $d$ CIs.
- **Descriptives Table (`equivalence_{ind,paired,one}_descriptives`, when `descriptives = True`):** Reports `[variable, (Group), N, Mean, SD, SE]`.
- **Equivalence Bounds Plot (`plots/bounds*`, `equivalence_bounds_plot`):** Theme-free Vega-Lite v6 chart showing a shaded equivalence band `[low_bound, high_bound]` (clipped to plot domain when one-sided infinite), dashed equivalence boundary lines, a dotted reference line (`0.0` for Independent/Paired/Cohen's $d$; `mu` for One-Sample Raw), the point estimate dot, and capped $100(1 - 2\alpha)$% CI error bar (`clip = True` on all marks).

---

## 5. Known Differences vs. `jaspEquivalenceTTests` R & `TOSTER`

| Area | `jaspEquivalenceTTests` R + `TOSTER` | `jasp-equivalence-ttests` (Classical TOST) |
|---|---|---|
| **Cohen's $d$ Equivalence CI** | Legacy `TOSTER 0.3.4` (`dataTOST*`) computes an approximate Wald/symmetric normal CI around $d$ (or skips exact noncentral $t$ inversion). | Computes exact two-sided $100(1 - 2\alpha)$% CIs for Cohen's $d$ via Brent root-finding on the noncentral $t$ CDF (`noncentral_t_ci_for_d`), documented in the Equivalence Bounds footnote. |
| **Extreme-Scale Numerical Stability** | Direct `var()` and `TOSTER::dataTOSTtwo` overflow near $10^{155}$ and underflow near $10^{-160}$. | Uses scale-factored `u1, u2` in `compute_tost_independent` and `safe_mean_and_std` across all three analyses for exact invariance across extreme scales. |
| **One-Sided Infinite Bounds** | Handled via conditional branches in `jaspEquivalenceTTests`. | Cleanly supports `equivalenceRegion = "lower"` ($L = -\infty$) and `"upper"` ($U = +\infty$), mapping degenerate tests to $t = \pm\infty, p = 0$ and clipping the shaded plot band to the axis domain. |
| **Paired Descriptives Missing-Value Rule** | Follows `jaspTTests` marginal-variable summaries unless listwise across pairs. | Uses `excludeListwise` only when $> 2$ unique variables appear across `pairs`, matching the 2-variable equivalence of pairwise and listwise deletion for a single pair. |
