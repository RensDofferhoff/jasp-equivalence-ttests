"""Theme-free Altair / Vega-Lite v6 plots for `jasp_equivalence_ttests`."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp_graphs as jg


def _eq_bf_symbol(bf_type: jg.BFType) -> str:
    if bf_type == "BF01":
        return "BF∉∈"
    if bf_type == "LogBF10":
        return "log(BF∈∉)"
    return "BF∈∉"


def _eq_evidence_label(bf_in_out: float) -> str:
    if math.isnan(bf_in_out) or bf_in_out < 0.0:
        return "Indeterminate"
    if bf_in_out == 1.0:
        return "No evidence"
    if bf_in_out == 0.0:
        return "Extreme for H∉"
    if bf_in_out > 1.0:
        mag = bf_in_out
        target = "H∈"
    else:
        mag = 1.0 / bf_in_out
        target = "H∉"
    if mag < 3.0:
        strength = "Anecdotal"
    elif mag < 10.0:
        strength = "Moderate"
    elif mag < 30.0:
        strength = "Strong"
    elif mag < 100.0:
        strength = "Very strong"
    else:
        strength = "Extreme"
    return f"{strength} for {target}"


def _eq_pizza(bf_in_out: float, *, size: int = 76) -> alt.Chart:
    p_in, p_out = jg.bf_posterior_probs(bf_in_out)
    df = pl.DataFrame(
        [
            {"hypothesis": "data | H∈", "prob": p_in, "order": 0},
            {"hypothesis": "data | H∉", "prob": p_out, "order": 1},
        ]
    )
    radius = max(16, int(size * 0.44))
    return (
        alt.Chart(df)
        .mark_arc(outerRadius=radius, strokeWidth=1.0)
        .encode(
            theta=alt.Theta("prob:Q", stack=True),
            order=alt.Order("order:Q"),
            color=alt.Color(
                "hypothesis:N",
                title=None,
                legend=alt.Legend(orient="right", labelFontSize=10, symbolSize=60),
            ),
            tooltip=[
                alt.Tooltip("hypothesis:N", title="Evidence"),
                alt.Tooltip("prob:Q", format=".1%", title="P(H | data)"),
            ],
        )
        .properties(width=size, height=size)
    )


def _eq_summary_header(
    lines: list[str],
    *,
    bf_in_out: float,
    show_pizza: bool,
    width: int,
) -> alt.Chart | alt.HConcatChart:
    text_df = pl.DataFrame([{"line": line, "row": idx} for idx, line in enumerate(lines)])
    text_width = max(180, width - 190) if show_pizza else width
    summary = (
        alt.Chart(text_df)
        .mark_text(align="left", baseline="middle", fontSize=11)
        .encode(
            x=alt.value(6),
            y=alt.Y("row:O", axis=None),
            text="line:N",
        )
        .properties(width=text_width, height=max(64, len(lines) * 18))
    )
    if not show_pizza:
        return summary
    pizza = _eq_pizza(bf_in_out, size=76)
    return alt.hconcat(summary, pizza, spacing=12).resolve_scale(color="independent")


def equivalence_bounds_plot(
    *,
    estimate: float,
    ci_lower: float,
    ci_upper: float,
    low_bound: float,
    high_bound: float,
    ci_level: float,
    y_label: str,
    reference_value: float | None = 0.0,
    width: int = 380,
    height: int = 300,
) -> alt.LayerChart:
    """Classical TOST equivalence bounds chart (shaded region, CI error bar, exact point estimate)."""
    y_label = jg.decode_label(y_label)
    anchors: list[float] = [estimate, ci_lower, ci_upper]
    if math.isfinite(low_bound):
        anchors.append(low_bound)
    if math.isfinite(high_bound):
        anchors.append(high_bound)
    if reference_value is not None and math.isfinite(reference_value):
        anchors.append(reference_value)
    fin = [v for v in anchors if math.isfinite(v)]
    if not fin:
        fin = [-1.0, 1.0]
    lo_a, hi_a = min(fin), max(fin)
    span = max(hi_a - lo_a, 0.2)
    pad = 0.15 * span
    breaks = jg.pretty_breaks(lo_a - pad, hi_a + pad)
    y_min = float(min(breaks[0], lo_a - pad))
    y_max = float(max(breaks[-1], hi_a + pad))

    band_lo = low_bound if math.isfinite(low_bound) else y_min
    band_hi = high_bound if math.isfinite(high_bound) else y_max
    band_lo = max(y_min, min(y_max, band_lo))
    band_hi = max(y_min, min(y_max, band_hi))

    y_scale = alt.Scale(domain=[y_min, y_max], zero=False)
    y_axis = alt.Axis(title=y_label)
    x_enc = alt.X(
        "slot:N",
        title=None,
        axis=alt.Axis(ticks=False, labels=False, domain=False),
    )

    ci_pct = int(round(ci_level * 100))
    band_df = pl.DataFrame(
        [
            {
                "y1": float(band_lo),
                "y2": float(band_hi),
                "region": "Equivalence region",
            }
        ]
    )
    band_layer = (
        alt.Chart(band_df)
        .mark_rect(opacity=0.22, clip=True)
        .encode(
            y=alt.Y("y1:Q", scale=y_scale, axis=y_axis, title=y_label),
            y2=alt.Y2("y2:Q"),
            tooltip=[
                alt.Tooltip("region:N", title="Region"),
                alt.Tooltip("y1:Q", format=".4f", title="Lower bound"),
                alt.Tooltip("y2:Q", format=".4f", title="Upper bound"),
            ],
        )
    )
    layers: list[alt.Chart] = [band_layer]

    # Dashed horizontal lines marking finite equivalence bounds
    b_rows: list[dict[str, float | str]] = []
    if math.isfinite(low_bound):
        b_rows.append({"y": float(low_bound), "bound": "Lower equivalence bound"})
    if math.isfinite(high_bound):
        b_rows.append({"y": float(high_bound), "bound": "Upper equivalence bound"})
    if b_rows:
        layers.append(
            alt.Chart(pl.DataFrame(b_rows))
            .mark_rule(strokeDash=[4, 4], opacity=0.55, strokeWidth=1.0, clip=True)
            .encode(
                y=alt.Y("y:Q", scale=y_scale, title=y_label),
                tooltip=[
                    alt.Tooltip("bound:N", title="Bound"),
                    alt.Tooltip("y:Q", format=".4f", title=y_label),
                ],
            )
        )

    if reference_value is not None and math.isfinite(reference_value):
        layers.append(
            alt.Chart(pl.DataFrame([{"y": float(reference_value), "label": "Reference"}]))
            .mark_rule(strokeDash=[2, 2], opacity=0.45, strokeWidth=1.0, clip=True)
            .encode(y=alt.Y("y:Q", scale=y_scale, title=y_label))
        )

    est_df = pl.DataFrame(
        [
            {
                "slot": "Estimate",
                "est": float(estimate),
                "lo": float(ci_lower),
                "hi": float(ci_upper),
            }
        ]
    )
    ci_rule = (
        alt.Chart(est_df)
        .mark_rule(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", scale=y_scale, title=y_label),
            y2=alt.Y2("hi:Q"),
            tooltip=[
                alt.Tooltip("est:Q", format=".4f", title="Estimate"),
                alt.Tooltip("lo:Q", format=".4f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("hi:Q", format=".4f", title=f"{ci_pct}% CI Upper"),
            ],
        )
    )
    cap_df = pl.DataFrame(
        [
            {"slot": "Estimate", "y": float(ci_lower), "label": f"{ci_pct}% CI Lower"},
            {"slot": "Estimate", "y": float(ci_upper), "label": f"{ci_pct}% CI Upper"},
        ]
    )
    ci_caps = (
        alt.Chart(cap_df)
        .mark_tick(thickness=2.0, size=18, orient="horizontal", clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("y:Q", scale=y_scale, title=y_label),
            tooltip=[
                alt.Tooltip("label:N", title="Bound"),
                alt.Tooltip("y:Q", format=".4f", title=y_label),
            ],
        )
    )
    pt = (
        alt.Chart(est_df)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("est:Q", scale=y_scale, title=y_label),
            tooltip=[
                alt.Tooltip("est:Q", format=".4f", title="Estimate"),
                alt.Tooltip("lo:Q", format=".4f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("hi:Q", format=".4f", title=f"{ci_pct}% CI Upper"),
            ],
        )
    )
    layers.extend([ci_rule, ci_caps, pt])
    return alt.layer(*layers).properties(width=width, height=height)


def equivalence_prior_posterior_plot(
    x: Sequence[float] | np.ndarray,
    prior_density: Sequence[float] | np.ndarray,
    posterior_density: Sequence[float] | np.ndarray,
    *,
    lower_bound: float,
    upper_bound: float,
    bf_in_out: float,
    log_bf_in_out: float | None = None,
    median: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    prior_prob_in: float | None = None,
    post_prob_in: float | None = None,
    parameter_label: str = "Effect size δ",
    bf_type: jg.BFType = "BF10",
    show_additional_info: bool = True,
    width: int = 480,
    height: int = 300,
) -> alt.LayerChart | alt.VConcatChart:
    """Theme-free Bayesian Equivalence Prior & Posterior plot with shaded equivalence region."""
    parameter_label = jg.decode_label(parameter_label)
    x_arr = np.asarray(x, dtype=np.float64)
    pr_arr = np.asarray(prior_density, dtype=np.float64)
    po_arr = np.asarray(posterior_density, dtype=np.float64)
    if not (len(x_arr) == len(pr_arr) == len(po_arr)) or len(x_arr) < 2:
        raise ValueError("x, prior_density, and posterior_density must be same-length sequences of length >= 2")

    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    pr_arr = pr_arr[order]
    po_arr = po_arr[order]

    max_y = float(max(np.nanmax(pr_arr), np.nanmax(po_arr), 1e-9))
    y_top = max_y * (1.22 if (show_additional_info and ci_lower is not None and ci_upper is not None) else 1.1)
    y_scale = alt.Scale(domain=[0.0, y_top])

    # Shade equivalence interval under both prior and posterior curves
    x_lo = max(float(x_arr[0]), float(lower_bound)) if math.isfinite(lower_bound) else float(x_arr[0])
    x_hi = min(float(x_arr[-1]), float(upper_bound)) if math.isfinite(upper_bound) else float(x_arr[-1])
    layers: list[alt.Chart] = []

    if x_hi > x_lo:
        xx = np.linspace(x_lo, x_hi, 200)
        pr_in = np.interp(xx, x_arr, pr_arr)
        po_in = np.interp(xx, x_arr, po_arr)
        pr_area_df = pl.DataFrame({"x": xx.tolist(), "density": pr_in.tolist()})
        po_area_df = pl.DataFrame({"x": xx.tolist(), "density": po_in.tolist()})
        layers.append(
            alt.Chart(pr_area_df)
            .mark_area(opacity=0.16, clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label),
                y=alt.Y("density:Q", title="Density", scale=y_scale),
            )
        )
        layers.append(
            alt.Chart(po_area_df)
            .mark_area(opacity=0.30, clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label),
                y=alt.Y("density:Q", title="Density", scale=y_scale),
            )
        )

    # Dashed boundary rules at finite equivalence bounds
    b_rows: list[dict[str, float | str]] = []
    if math.isfinite(lower_bound):
        b_rows.append({"x": float(lower_bound), "bound": "Lower bound"})
    if math.isfinite(upper_bound):
        b_rows.append({"x": float(upper_bound), "bound": "Upper bound"})
    if b_rows:
        layers.append(
            alt.Chart(pl.DataFrame(b_rows))
            .mark_rule(strokeDash=[3, 3], opacity=0.6, strokeWidth=1.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label),
                tooltip=[
                    alt.Tooltip("bound:N", title="Boundary"),
                    alt.Tooltip("x:Q", format=".4f", title=parameter_label),
                ],
            )
        )

    curves_df = pl.DataFrame(
        {
            "x": np.concatenate([x_arr, x_arr]).tolist(),
            "density": np.concatenate([pr_arr, po_arr]).tolist(),
            "curve": ["Prior"] * len(x_arr) + ["Posterior"] * len(x_arr),
        }
    )
    lines = (
        alt.Chart(curves_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=parameter_label),
            y=alt.Y("density:Q", title="Density", scale=y_scale),
            strokeDash=alt.StrokeDash(
                "curve:N",
                title=None,
                sort=["Posterior", "Prior"],
                scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
            ),
            color=alt.Color("curve:N", title=None, sort=["Posterior", "Prior"]),
            tooltip=[
                alt.Tooltip("curve:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title=parameter_label),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )
    layers.append(lines)

    if show_additional_info and ci_lower is not None and ci_upper is not None:
        bar_y = max_y * 1.12
        ci_pct = int(round(ci_level * 100))
        ci_df = pl.DataFrame([{"lo": float(ci_lower), "hi": float(ci_upper), "y": bar_y}])
        layers.append(
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.0, clip=True)
            .encode(x=alt.X("lo:Q", title=parameter_label), x2="hi:Q", y=alt.Y("y:Q", title="Density", scale=y_scale))
        )
        ticks_df = pl.DataFrame(
            [
                {"x": float(ci_lower), "y": bar_y, "label": f"{ci_pct}% CI Lower"},
                {"x": float(ci_upper), "y": bar_y, "label": f"{ci_pct}% CI Upper"},
            ]
        )
        layers.append(
            alt.Chart(ticks_df)
            .mark_tick(thickness=2.0, size=10, orient="vertical", clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label),
                y=alt.Y("y:Q", title="Density", scale=y_scale),
                tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Value")],
            )
        )
        if median is not None and math.isfinite(median):
            med_df = pl.DataFrame([{"x": float(median), "y": bar_y, "label": "Posterior Median"}])
            layers.append(
                alt.Chart(med_df)
                .mark_point(filled=True, size=65, clip=True)
                .encode(
                    x=alt.X("x:Q", title=parameter_label),
                    y=alt.Y("y:Q", title="Density", scale=y_scale),
                    tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Median")],
                )
            )

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_additional_info:
        return main_chart

    sym = _eq_bf_symbol(bf_type)
    lines_text = [
        f"{sym} = {jg.format_bf_text(bf_in_out, bf_type, log_bf10=log_bf_in_out)}  ({_eq_evidence_label(bf_in_out)})",
    ]
    if bf_type == "BF10":
        lines_text.append(
            f"BF∉∈ = {jg.format_bf_text(bf_in_out, 'BF01', log_bf10=log_bf_in_out)}"
        )
    if median is not None and ci_lower is not None and ci_upper is not None:
        ci_pct = int(round(ci_level * 100))
        lines_text.append(f"median = {median:.3f}, {ci_pct}% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
    if prior_prob_in is not None and post_prob_in is not None:
        lines_text.append(f"P(δ ∈ I) = {prior_prob_in:.3f} → {post_prob_in:.3f}")

    header = _eq_summary_header(lines_text, bf_in_out=bf_in_out, show_pizza=True, width=width)
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", shape="independent", strokeDash="independent"
    )


def _equivalence_jeffreys_layers(
    base_layers: list[alt.Chart],
    *,
    x_max: float,
    y_min: float,
    y_max: float,
    bf_type: jg.BFType,
    y_title: str,
) -> list[alt.Chart]:
    cutoffs = (1.0 / 100.0, 1.0 / 30.0, 1.0 / 10.0, 1.0 / 3.0, 1.0, 3.0, 10.0, 30.0, 100.0)
    top_lbl, bot_lbl = ("H∉", "H∈") if bf_type == "BF01" else ("H∈", "H∉")

    def _to_y(v: float) -> float:
        return math.log(v) if bf_type == "LogBF10" else v

    lo_b, hi_b = min(y_min, y_max), max(y_min, y_max)
    rules = [{"y": _to_y(c), "is_null": math.isclose(c, 1.0)} for c in cutoffs if lo_b <= _to_y(c) <= hi_b]
    bands = [
        (1.0, 3.0, f"Anecdotal ({top_lbl})"),
        (3.0, 10.0, f"Moderate ({top_lbl})"),
        (10.0, 30.0, f"Strong ({top_lbl})"),
        (30.0, 100.0, f"Very strong ({top_lbl})"),
        (100.0, 1e6, f"Extreme ({top_lbl})"),
        (1.0 / 3.0, 1.0, f"Anecdotal ({bot_lbl})"),
        (1.0 / 10.0, 1.0 / 3.0, f"Moderate ({bot_lbl})"),
        (1.0 / 30.0, 1.0 / 10.0, f"Strong ({bot_lbl})"),
        (1.0 / 100.0, 1.0 / 30.0, f"Very strong ({bot_lbl})"),
        (1e-6, 1.0 / 100.0, f"Extreme ({bot_lbl})"),
    ]
    labels: list[dict[str, float | str]] = []
    for b_lo, b_hi, lbl in bands:
        y_lo = max(_to_y(b_lo), lo_b)
        y_hi = min(_to_y(b_hi), hi_b)
        if y_hi <= y_lo:
            continue
        y_mid = 0.5 * (y_lo + y_hi) if bf_type == "LogBF10" else math.sqrt(y_lo * y_hi)
        labels.append({"x_edge": float(x_max), "y": y_mid, "evidence": lbl})

    y_scale = alt.Scale(type="linear") if bf_type == "LogBF10" else alt.Scale(type="log")
    out = list(base_layers)
    if rules:
        rdf = pl.DataFrame(rules)
        null_df = rdf.filter(pl.col("is_null"))
        other_df = rdf.filter(~pl.col("is_null"))
        if other_df.height > 0:
            out.insert(
                0,
                alt.Chart(other_df)
                .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0, clip=True)
                .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale)),
            )
        if null_df.height > 0:
            out.insert(
                0,
                alt.Chart(null_df)
                .mark_rule(opacity=0.6, strokeWidth=1.2, clip=True)
                .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale)),
            )
    if labels:
        out.append(
            alt.Chart(pl.DataFrame(labels))
            .mark_text(align="right", dx=-4, fontSize=9.5, opacity=0.65, clip=True)
            .encode(
                x=alt.X("x_edge:Q", title="n"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                text="evidence:N",
            )
        )
    return out


def equivalence_sequential_plot(
    n: Sequence[int] | np.ndarray,
    bf_in_out: Sequence[float] | np.ndarray,
    *,
    log_bf_in_out: Sequence[float] | np.ndarray | None = None,
    bf_type: jg.BFType = "BF10",
    robustness_curves: Mapping[str, Mapping[str, Sequence[float] | Sequence[int] | None]] | None = None,
    show_evidence_bands: bool = True,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Theme-free Bayesian Equivalence Sequential Analysis plot (BF∈∉ vs BF∉∈ + optional robustness overlay)."""
    n_arr = np.asarray(n, dtype=np.int64)
    bf_arr = np.asarray(bf_in_out, dtype=np.float64)
    if len(n_arr) != len(bf_arr) or len(n_arr) < 1:
        raise ValueError("n and bf_in_out must be same-length non-empty sequences")
    log_arr = np.asarray(log_bf_in_out, dtype=np.float64) if log_bf_in_out is not None else None

    plot_bf_type: jg.BFType = bf_type
    y_vals = [
        jg.bf_display_value(
            float(v),
            plot_bf_type,
            log_bf10=float(log_arr[i]) if log_arr is not None else None,
            allow_nan=True,
        )
        for i, v in enumerate(bf_arr)
    ]
    if plot_bf_type != "LogBF10" and any((not math.isfinite(y)) or y <= 0.0 for y in y_vals) and log_arr is not None:
        plot_bf_type = "LogBF10"
        y_vals = [float(v) for v in log_arr]

    y_title = _eq_bf_symbol(plot_bf_type)
    y_scale = alt.Scale(type="linear") if plot_bf_type == "LogBF10" else alt.Scale(type="log")

    all_y = list(y_vals)
    all_n = [int(v) for v in n_arr.tolist()]
    has_rob = bool(robustness_curves)

    if robustness_curves:
        rows_n = list(all_n)
        rows_y = list(y_vals)
        rows_prior = ["User prior"] * len(all_n)
        for nm, rc in robustness_curves.items():
            rc_n_raw = rc.get("n")
            rc_bf_raw = rc.get("bf10")
            if not rc_n_raw or not rc_bf_raw:
                continue
            rc_n = [int(v) for v in np.asarray(rc_n_raw, dtype=np.int64).tolist()]
            rc_bf = np.asarray(rc_bf_raw, dtype=np.float64)
            rc_lbf = np.asarray(rc["log_bf10"], dtype=np.float64) if rc.get("log_bf10") is not None else None
            rc_y = [
                jg.bf_display_value(
                    float(v),
                    plot_bf_type,
                    log_bf10=float(rc_lbf[i]) if rc_lbf is not None else None,
                    allow_nan=True,
                )
                for i, v in enumerate(rc_bf)
            ]
            rows_n.extend(rc_n)
            rows_y.extend(rc_y)
            rows_prior.extend([str(nm)] * len(rc_n))
            all_y.extend(rc_y)
            all_n.extend(rc_n)
        seq_df = pl.DataFrame({"n": rows_n, "y": rows_y, "prior": rows_prior}).filter(pl.col("y").is_finite())
        line = (
            alt.Chart(seq_df)
            .mark_line(point=len(n_arr) <= 80, strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("n:Q", title="n"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                color=alt.Color("prior:N", title="Prior"),
                strokeDash=alt.StrokeDash("prior:N", title="Prior"),
                tooltip=[
                    alt.Tooltip("prior:N", title="Prior"),
                    alt.Tooltip("n:Q", title="n"),
                    alt.Tooltip("y:Q", format=".3f", title=y_title),
                ],
            )
        )
    else:
        seq_df = pl.DataFrame({"n": all_n, "y": y_vals}).filter(pl.col("y").is_finite())
        line = (
            alt.Chart(seq_df)
            .mark_line(point=len(n_arr) <= 80, strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("n:Q", title="n"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                tooltip=[
                    alt.Tooltip("n:Q", title="n"),
                    alt.Tooltip("y:Q", format=".3f", title=y_title),
                ],
            )
        )

    layers: list[alt.Chart] = [line]
    fin_y = [v for v in all_y if math.isfinite(v)]
    if show_evidence_bands and fin_y:
        null_y = 0.0 if plot_bf_type == "LogBF10" else 1.0
        layers = _equivalence_jeffreys_layers(
            layers,
            x_max=float(max(all_n)),
            y_min=min(min(fin_y), null_y),
            y_max=max(max(fin_y), null_y),
            bf_type=plot_bf_type,
            y_title=y_title,
        )

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_pizza:
        return main_chart

    final_bf = float(bf_arr[-1])
    final_lbf = float(log_arr[-1]) if log_arr is not None else None
    hdr_sym = _eq_bf_symbol(bf_type)
    header = _eq_summary_header(
        [
            f"Final (n = {int(n_arr[-1])}): {hdr_sym} = {jg.format_bf_text(final_bf, bf_type, log_bf10=final_lbf)}",
            _eq_evidence_label(final_bf),
        ],
        bf_in_out=final_bf if math.isfinite(final_bf) and final_bf >= 0.0 else 1.0,
        show_pizza=True,
        width=width,
    )
    if has_rob:
        return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
            color="independent", strokeDash="independent"
        )
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(color="independent")
