"""Figures for what the model relies on, in the OPERA figure style.

``figure_attribution_atlas`` (scientific)
    every outcome by clinical domain: what makes patients differ in predicted
    risk, by source and by time before treatment, and which findings raise or
    lower which risks, with the cells where an effect was expected boxed.
``figure_attribution_structure`` (scientific)
    which outcomes rest on the same parts of the history, and what each part
    of the record adds to discrimination, for individual outcomes grouped by
    clinical domain.
``figure_patient_tracks`` (clinical)
    one patient's history read for several complications: one track per
    outcome, with the episodes of care that move each risk at their time.
"""

from __future__ import annotations

import re

import textwrap

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle

from opera.visualization.style import PALETTE, TITLE_SIZE


def outcome_name(outcome, *, short=False):
    from opera.visualization.outcome_names import outcome_display_name

    if outcome == "overall_survival":
        return "Death"
    name = outcome_display_name(outcome)
    if short:
        name = (name.replace(" composite", "").replace("Serious infection", "Infection")
                .replace(" (G3+)", " G3+"))
    return name


def _title(ax, letter, text, **kwargs):
    kwargs.setdefault('fontsize', TITLE_SIZE)
    ax.set_title(f"{letter}  {text}", loc="left", **kwargs)


def _fig_heading(fig, x, y, letter, text, *, size=TITLE_SIZE, va="top"):
    """A figure-level panel heading with a bold letter, as in the other plates."""
    renderer = fig.canvas.get_renderer()
    head = fig.text(x, y, letter, fontsize=size, fontweight="bold", va=va,
                    color=PALETTE["ink"])
    props = head.get_fontproperties().copy()
    props.set_weight("normal")
    gap = (renderer.get_text_width_height_descent("x  x", props, ismath=False)[0]
           - renderer.get_text_width_height_descent("xx", props, ismath=False)[0])
    width = head.get_window_extent(renderer).width + gap
    fig.text(x + width / fig.bbox.width, y, text, fontsize=size, va=va, color=PALETTE["ink"])


def _estimated_findings(concepts, findings):
    """Drop concept columns with no estimate for any outcome.

    A concept without carriers in the analysed histories (in the synthetic
    proof: codes the generator never emits, e.g. ALT or sodium bins) would
    otherwise be an all-grey column. The dropped labels are kept on the figure
    as ``fig.dropped_concepts`` for the caption.
    """
    if not len(concepts):
        return findings, []
    estimated = set(concepts.loc[concepts.mean_pp.notna(), "label"])
    return ([f for f in findings if f in estimated],
            [f for f in findings if f not in estimated])


RESTRICTION_SHORT = {"Only the timing of care": "Timing\nonly",
                     "Without laboratory results": "No\nlabs",
                     "Without medication": "No\nmeds", "Without diagnoses": "No\ndiagn.",
                     "Without region and specialty": "No\nregion",
                     "Only the last year": "Last\nyear",
                     "Last 7 days hidden": "No last\n7 days",
                     "Last 28 days hidden": "No last\n28 days"}


WINDOW_COLORS = {"Last 30 days": "#1A237E", "31 days to 1 year": "#5C7AEA",
                 "Over 1 year": "#AEB8DA", "No time": "#737D8C"}
REFERENCE_COLOR = "#ECEEF1"  # the timing of care alone: neutral, not a source


def _domain_rows(outcomes, domains):
    """Row layout with a bold header row before each clinical domain."""
    import yaml
    from pathlib import Path

    from opera.visualization.paper_figures import SHORT_GROUP
    from opera.visualization.paper_taxonomy import DISPLAY_GROUPS

    order = list(yaml.safe_load(Path(DISPLAY_GROUPS).read_text()))
    rank = {d: i for i, d in enumerate(order)}
    present = sorted({domains.get(o, "Other") for o in outcomes},
                     key=lambda d: (rank.get(d, 99), d))
    rows, labels, headers = [], [], []
    for domain in present:
        headers.append(len(rows))
        rows.append(None)
        labels.append(SHORT_GROUP.get(domain, domain))
        for outcome in sorted((o for o in outcomes if domains.get(o, "Other") == domain),
                              key=outcome_name):
            rows.append(outcome)
            labels.append(outcome_name(outcome))
    return rows, labels, headers


def _row_axis(ax, rows, labels, headers, *, show):
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), labels if show else [""] * len(rows))
    ax.tick_params(axis="y", length=0, labelsize=5.4)
    if show:
        for index in headers:
            tick = ax.get_yticklabels()[index]
            tick.set_fontweight("bold")
            tick.set_fontsize(6.2)
            tick.set_color(PALETTE["ink"])
    for index in headers[1:]:
        ax.axhline(index - 0.5, color=PALETTE["grid"], lw=0.8)


def _stacked_shares(ax, table, rows, order, colors):
    values = table.pivot_table(index="outcome", columns="group", values="share")
    # Display magnitude shares; preserve negative covariance using hatching.
    values = values.reindex(columns=[n for n in order if n in values])
    totals = values.abs().sum(axis=1).replace(0, np.nan)
    values = values.div(totals, axis=0) * 100
    right = np.zeros(len(rows))
    present = [r for r in rows if r is not None and r in values.index]
    for name in values:
        heights = np.array([values[name].get(r, 0.0) if r is not None else 0.0 for r in rows])
        heights = np.nan_to_num(heights)
        bars = ax.barh(range(len(rows)), np.abs(heights), left=right,
                       color=colors[name], height=0.78, lw=0.5, edgecolor="white")
        for bar, value in zip(bars, heights):
            if value < 0:
                bar.set_hatch("////")
                bar.set_edgecolor(PALETTE["ink"])
                bar.set_linewidth(0.3)
        right += np.abs(heights)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=5.8, length=2)
    ax.grid(False)
    for spine in ("right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    return present


def figure_attribution_atlas(variance_sources, variance_windows, concepts, *, domains=None,
                             mark=None):
    """What the model relies on, for every outcome.

    Rows are outcomes grouped by clinical domain. A: the differences in
    predicted risk between patients (variance of the predicted log-odds)
    divided into the part carried by the timing of care, age and subtype alone
    (grey) and the parts carried by what was recorded, by source. B: the same
    division by time before treatment. C: how much each finding changes the
    predicted log-odds among the patients who have it;
    dots mark 95% intervals that exclude zero.
    """
    from opera.interpretability.attribution_patterns import REFERENCE
    from opera.visualization.paper_figures import RISK_CMAP, SOURCE_COLORS, watermark
    from opera.visualization.paper_taxonomy import outcome_endpoint_groups

    if 'scale' in concepts and len(concepts) and not concepts.scale.eq('logit').all():
        raise ValueError('Odds-ratio attribution displays require logit-scale concept summaries')
    domains = domains or outcome_endpoint_groups()
    outcomes = list(dict.fromkeys(variance_sources.outcome))
    rows, labels, headers = _domain_rows(outcomes, domains)
    findings = list(dict.fromkeys(concepts.label)) if len(concepts) else []
    findings, dropped = _estimated_findings(concepts, findings)
    # 30 Nov, as Figure 8: headings on the plot top, axis labels, finding names and legends
    # underneath, the colour bar beside the heatmap.
    height = 0.14 * len(rows) + 2.75
    fig = plt.figure(figsize=(9.2, height))
    grid = fig.add_gridspec(1, 3, width_ratios=[2.2, 1.3, max(2.0, 0.2 * len(findings))],
                            wspace=0.06, left=0.25, right=0.935,
                            top=1 - 0.42 / height, bottom=2.05 / height)
    panel_y = 1 - 0.16 / height
    legend_y = 1.55 / height

    ax = fig.add_subplot(grid[0])
    source_colors = {REFERENCE: REFERENCE_COLOR,
                     **{k: v for k, v in SOURCE_COLORS.items() if k != "Other"}}
    _stacked_shares(ax, variance_sources, rows, list(source_colors), source_colors)
    _row_axis(ax, rows, labels, headers, show=True)
    fig.canvas.draw()
    _left_a = min(ax.bbox.x0, ax.yaxis.get_tightbbox(fig.canvas.get_renderer()).x0) / fig.bbox.width
    _fig_heading(fig, _left_a, panel_y, "A", "By source")
    ax.xaxis.tick_bottom()
    fig.legend(handles=[Patch(color=c, label=n if n != REFERENCE else "Timing of care alone")
                       for n, c in source_colors.items()],
              loc="upper center", bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1) / 2, legend_y),
              ncol=2,
              frameon=False, fontsize=6, handlelength=1.0, columnspacing=0.8,
              title='Record source (hatched: counteracting)', title_fontsize=7)
    ax.set_xlabel("Contribution magnitude (%)", fontsize=6)

    bx = fig.add_subplot(grid[1])
    window_colors = {REFERENCE: REFERENCE_COLOR, **WINDOW_COLORS}
    _stacked_shares(bx, variance_windows, rows, list(window_colors), window_colors)
    _row_axis(bx, rows, labels, headers, show=False)
    _fig_heading(fig, bx.get_position().x0, panel_y, "B", "By time")
    bx.xaxis.tick_bottom()
    fig.legend(handles=[Patch(color=c, label=n.replace("No time", "Background")
                             .replace("31 days to 1 year", "1 month to 1 year"))
                       for n, c in WINDOW_COLORS.items()],
              loc="upper center", bbox_to_anchor=((bx.get_position().x0 + bx.get_position().x1) / 2, legend_y),
              ncol=1,
              frameon=False, fontsize=6, handlelength=1.0,
              title='History window', title_fontsize=7)
    bx.set_xlabel("Share (%)", fontsize=6)

    if findings:
        cx = fig.add_subplot(grid[2])
        values = concepts.pivot_table(index="outcome", columns="label", values="mean_pp")
        matrix = np.array([[values.at[r, f] if r is not None and r in values.index
                            and f in values else np.nan for f in findings] for r in rows])
        limit = max(0.05, float(np.nanquantile(np.abs(matrix), 0.98)))
        image = cx.imshow(np.ma.masked_invalid(matrix), cmap=RISK_CMAP,
                          norm=TwoSlopeNorm(0, -limit, limit), aspect="auto",
                          interpolation="nearest")
        cx.grid(False)
        for row in concepts.itertuples():
            if row.outcome not in rows or row.label not in findings:
                continue
            i, j = rows.index(row.outcome), findings.index(row.label)
            if np.isfinite(row.lower_pp) and (row.lower_pp > 0 or row.upper_pp < 0):
                cx.scatter(j, i, s=3, color="white", edgecolors=PALETTE["ink"],
                           linewidths=0.3, zorder=3)
        for index in headers:
            cx.axhspan(index - 0.5, index + 0.5, color="white", zorder=2, lw=0)
        cx.set_xticks(range(len(findings)), findings, fontsize=5.6, rotation=90)
        _row_axis(cx, rows, labels, headers, show=False)
        cx.xaxis.tick_bottom()
        cx.tick_params(axis="x", length=0, pad=3)
        for spine in cx.spines.values():
            spine.set_visible(False)
        tested = concepts.loc[concepts.verdict.isin(["supported", "contradicted",
                                                     "inconclusive"])]
        supported = int((tested.verdict == "supported").sum())
        _fig_heading(fig, cx.get_position().x0, panel_y, "C", "Findings and predicted risk")
        position = cx.get_position()
        cax = fig.add_axes([position.x1 + 0.01, position.y0 + 0.3 * position.height,
                            0.011, 0.4 * position.height])
        bar = fig.colorbar(image, cax=cax, orientation="vertical",
                           extend='both' if np.any(np.abs(matrix[np.isfinite(matrix)]) > limit) else 'neither')
        bar.set_label("Odds ratio among patients with the finding (model)", fontsize=5.6)
        bar.ax.tick_params(labelsize=5.4)
        bar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"×{np.exp(v):.2f}"))
        bar.outline.set_visible(False)
    # Mapping status (e.g. provisional concept mappings) belongs in the caption.
    fig.dropped_concepts = dropped
    watermark(fig, mark)
    return fig


def figure_attribution_structure(similarity, restrictions=None, *, outcome_restrictions=None,
                                 domains=None, mark=None):
    """Episode-attribution agreement and input-removal effects, outcome by outcome.

    Both panels use exactly the same outcome rows and clinical-domain headings.
    ``restrictions`` supplies the separate all-outcome summary; the endpoint
    estimates in ``outcome_restrictions`` must come from input_restriction_auc.csv.
    Family averages must never be painted as individual-outcome estimates.
    """
    from opera.visualization.paper_figures import BANK_CMAP, RISK_CMAP, watermark
    from opera.visualization.paper_taxonomy import outcome_endpoint_groups

    domains = domains if domains is not None else outcome_endpoint_groups()
    if outcome_restrictions is None and restrictions is not None and "outcome" in restrictions:
        outcome_restrictions, restrictions = restrictions, None
    if similarity.duplicated(["outcome_a", "outcome_b"]).any():
        raise ValueError("Select one attribution horizon: duplicate outcome pairs")
    outcomes_present = list(dict.fromkeys([*similarity.outcome_a, *similarity.outcome_b]))
    if outcome_restrictions is not None:
        outcomes_present = list(dict.fromkeys([*outcomes_present, *outcome_restrictions.outcome]))
    rows, labels, headers = _domain_rows(outcomes_present, domains)
    outcomes = [o for o in rows if o is not None]
    # Header rows/columns stay empty, so both panels have identical geometry.
    matrix = (similarity.pivot(index="outcome_a", columns="outcome_b", values="spearman")
              .reindex(index=rows, columns=rows))
    pairs = similarity.loc[(similarity.outcome_a < similarity.outcome_b)
                           & similarity.spearman.notna()]
    same = pairs.outcome_a.map(domains) == pairs.outcome_b.map(domains)
    within = pairs.loc[same].spearman.median() if same.any() else np.nan
    between = pairs.loc[~same].spearman.median() if (~same).any() else np.nan

    has_b = outcome_restrictions is not None and len(outcome_restrictions) > 0
    if restrictions is not None and len(restrictions) and not has_b:
        raise ValueError("Individual-outcome panel B requires outcome_restrictions from "
                         "input_restriction_auc.csv; family averages are not sufficient")
    if has_b and outcome_restrictions.duplicated(["outcome", "restriction"]).any():
        raise ValueError("Select one restriction horizon: duplicate outcome/restriction rows")

    height = max(5.4, 0.12 * len(rows) + 2.65)  # 30 Nov: +0.6 in for B's full column names
    fig = plt.figure(figsize=(11.0 if has_b else 9.2, height))
    grid = fig.add_gridspec(1, 2 if has_b else 1,
                            width_ratios=[2.05, 1.35] if has_b else [1],
                            left=0.25 if has_b else 0.29, right=0.985, top=1 - 1.85 / height,
                            bottom=1.10 / height, wspace=0.16)
    ax = fig.add_subplot(grid[0])
    cmap = RISK_CMAP.reversed().copy()
    cmap.set_bad("#ECEEF1")
    image = ax.imshow(matrix.to_numpy(float), cmap=cmap,
                      norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest", aspect="auto")
    ax.grid(False)
    for k, start in enumerate(headers):
        end = headers[k + 1] if k + 1 < len(headers) else len(rows)
        ax.add_patch(Rectangle((start + 0.5, start + 0.5), end - start - 1,
                               end - start - 1, fill=False, ec=PALETTE["ink"], lw=0.6))
        ax.axhspan(start - 0.5, start + 0.5, color="white", lw=0)
        ax.axvspan(start - 0.5, start + 0.5, color="white", lw=0)
    _row_axis(ax, rows, labels, headers, show=True)
    ax.tick_params(axis="y", labelsize=6, pad=4)
    for i in headers:
        ax.get_yticklabels()[i].set_fontsize(6.5)
    # Columns follow the same domain/outcome order as the unnumbered rows.
    centres, domain_labels = [], []
    for k, start in enumerate(headers):
        end = headers[k + 1] if k + 1 < len(headers) else len(rows)
        centres.append((start + 1 + end - 1) / 2)
        domain_labels.append(labels[start])
    ax.set_xticks(centres, domain_labels, fontsize=6.2,
                  rotation=55, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=8, bottom=False, labelbottom=False)
    ax.set_xlabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    abox = ax.get_position()
    title_y = 1 + 1.62 / (abox.height * height)
    _title(ax, "A", "Agreement in episode attributions", y=title_y, pad=0)
    fig.agreement_medians = {"within": within, "between": between}
    fig.attribution_outcome_order = tuple(outcomes)
    fig.attribution_row_order = tuple(rows)

    # Explicit colourbar axes preserve row alignment across the two panels.
    bar_bottom = 0.55 / height
    bar_height = 0.08 / height
    cax = fig.add_axes([abox.x0, bar_bottom, abox.width, bar_height])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[-1, -.5, 0, .5, 1])
    bar.set_label("Spearman correlation of episode contributions", fontsize=6.2)
    bar.ax.tick_params(labelsize=5.8, length=2)
    bar.outline.set_visible(False)

    if has_b:
        bx = fig.add_subplot(grid[1], sharey=ax)
        restriction_names = list(dict.fromkeys(outcome_restrictions.restriction))
        table = (outcome_restrictions.pivot(index="outcome", columns="restriction",
                                           values="delta")
                 .reindex(index=rows, columns=restriction_names)) * 100
        summary = None
        if restrictions is not None and len(restrictions):
            all_rows = restrictions.loc[restrictions.group.eq("All outcomes")]
            if all_rows.duplicated("restriction").any():
                raise ValueError("Select one restriction horizon for the all-outcome summary")
            if len(all_rows):
                summary = all_rows.set_index("restriction").mean_delta.reindex(restriction_names) * 100
        finite = table.to_numpy()[np.isfinite(table.to_numpy())]
        if summary is not None:
            finite = np.r_[finite, summary.to_numpy()[np.isfinite(summary.to_numpy())]]
        limit = max(0.5, float(np.max(np.abs(finite)))) if len(finite) else 0.5
        norm = TwoSlopeNorm(0, -limit, limit)
        # Reuse the pooling figures' terracotta/teal colours, with a separate AUC-change
        # scale: negative is a loss of discrimination, positive is a gain.
        # Correlation in A is agreement, not predictive performance.
        change_cmap = BANK_CMAP.with_extremes(bad="#ECEEF1")
        bimage = bx.imshow(table.to_numpy(float), cmap=change_cmap, norm=norm,
                           aspect="auto", interpolation="nearest")
        bx.grid(False)
        for start in headers:
            bx.axhspan(start - 0.5, start + 0.5, color="white", lw=0)
        # Each cell carries its value (30 Nov, as Figure 8B); missing estimates show a dash,
        # visibly distinct from a zero change.
        for i, o in enumerate(rows):
            if o is not None:
                for j, value in enumerate(table.iloc[i]):
                    if not np.isfinite(value):
                        bx.text(j, i, "–", ha="center", va="center", fontsize=5.5,
                                color=PALETTE["ink_muted"])
                    else:
                        bx.text(j, i, f"{value:.1f}".replace("-", "−"), ha="center", va="center",
                                fontsize=4.6,
                                color="white" if abs(value) > .6 * limit else PALETTE["ink"])
        # Full restriction names, as in Figure 8B.
        column_labels = [re.sub(r"^Last (\d+) days hidden$", r"Without last \1 days", n)
                         for n in restriction_names]
        bx.set_xticks([])
        bx.xaxis.tick_top()
        bx.tick_params(axis="x", length=0, pad=5)
        bx.tick_params(axis="y", left=False, labelleft=False)
        bx.set_ylim(len(rows) - .5, -.5)
        for spine in bx.spines.values():
            spine.set_visible(False)
        bbox = bx.get_position()
        # Headers, overall summary, then individual outcomes. Keep this band
        # compact so A does not inherit a detached summary/title block.
        if summary is not None:
            sx = fig.add_axes([bbox.x0, bbox.y1 + 0.08 / height, bbox.width, 0.14 / height])
            sx.imshow(summary.to_numpy()[None, :], cmap=change_cmap, norm=norm, aspect="auto")
            sx.set_xticks(range(len(restriction_names)), column_labels, fontsize=6.2,
                          rotation=55, ha="left", rotation_mode="anchor")
            sx.xaxis.tick_top()
            sx.tick_params(axis="x", length=0, pad=4)
            sx.set_yticks([])
            sx.grid(False)
            for j, value in enumerate(summary):
                if np.isfinite(value):
                    sx.text(j, 0, f"{value:.1f}".replace("-", "−"), ha="center", va="center", fontsize=6,
                            color="white" if abs(value) > .6 * limit else PALETTE["ink"])
            bx.text(-.03, 1 + .15 / (bbox.height * height), "All outcomes",
                    transform=bx.transAxes, ha="right", va="center", fontsize=6,
                    color=PALETTE["ink_secondary"])
            for spine in sx.spines.values():
                spine.set_visible(False)
        else:
            bx.set_xticks(range(len(restriction_names)), column_labels, fontsize=6.2,
                          rotation=55, ha="left", rotation_mode="anchor")
        _title(bx, "B", "Input-removal effects", y=title_y, pad=0)
        bcax = fig.add_axes([bbox.x0, bar_bottom, bbox.width, bar_height])
        bbar = fig.colorbar(bimage, cax=bcax, orientation="horizontal")
        bbar.ax.xaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
        bbar.set_label("Δ time-dependent AUC ×100", fontsize=6.2)
        bbar.ax.tick_params(labelsize=5.8, length=2)
        bbar.outline.set_visible(False)
        fig.restriction_outcome_order = tuple(outcomes)
    watermark(fig, mark)
    return fig


def _sigmoid(value):
    return 1 / (1 + np.exp(-value))


def _tracks(ax, episodes, outcomes, *, scale="risk", label_top=5, size=1.0, levels=3,
            key=False, key_box=(0.42, -0.3, 0.58, 0.12)):
    """One patient's history read for several outcomes: one track per outcome.

    x is time before treatment (log scale, treatment on the right). Every
    episode of care is a faint dot on every track; episodes that move an
    outcome's risk are circles sized by how much and coloured by direction
    (sienna raises, indigo lowers). The episodes that matter most for any
    outcome are labelled once, above the tracks (up to two findings, each in
    full, and the timing), with a guide line through all tracks. ``key`` adds a
    circle-size key below the tracks.
    """
    from opera.visualization.paper_figures import RISK_CMAP

    x = lambda d: np.asarray(d, float) + 1.0  # noqa: E731  (treatment at 1)
    part = episodes.loc[episodes.outcome.isin(outcomes)]
    largest = max(float(part.contribution.abs().max()), 1e-9)
    strength = part.groupby("episode").contribution.apply(lambda v: v.abs().max())
    labelled = strength.sort_values(ascending=False).index[:label_top]
    info = part.drop_duplicates("episode").set_index("episode")
    chosen = info.loc[labelled].sort_values("start_days", ascending=False)
    step = 0.62
    for k, (episode, row) in enumerate(chosen.iterrows()):
        centre = np.sqrt(x(row.start_days) * x(row.end_days))
        level = -0.75 - step * (k % levels)
        ax.plot([centre, centre], [level + 0.12, len(outcomes) - 0.5], color=PALETTE["grid"],
                lw=0.8, zorder=0)
        findings = [textwrap.shorten(f, 34, placeholder="…")
                    for f in str(row.description).split("; ")[:2]]
        ax.text(centre, level - 0.02, "\n".join(findings), ha="center", va="bottom",
                fontsize=6.0, color=PALETTE["ink"], linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.92), zorder=5)
        ax.text(centre, level + 0.02, row.when, ha="center", va="top", fontsize=5.6,
                color=PALETTE["ink_muted"], zorder=5)
    for y, outcome in enumerate(outcomes):
        track = part.loc[part.outcome == outcome]
        ax.axhline(y, color=PALETTE["grid"], lw=0.8, zorder=1)
        ax.scatter(x(track.start_days), np.full(len(track), y), s=4, color="#C9CED6",
                   zorder=2, linewidths=0)
        strong = track.loc[track.contribution.abs() >= 0.08 * largest]
        areas = 20 + 520 * size * (strong.contribution.abs() / largest)
        colors = [RISK_CMAP(0.88) if c > 0 else RISK_CMAP(0.12) for c in strong.contribution]
        ax.scatter(x(strong.start_days), np.full(len(strong), y), s=areas, c=colors,
                   alpha=0.85, zorder=3, linewidths=0.6, edgecolors="white")
        for row in strong.itertuples():
            if abs(row.contribution) >= 0.35 * largest:
                text = (f"{row.contribution:+.1f}" if scale == "risk"
                        else f"{row.contribution:+.2f}")
                ax.text(x(row.start_days), y, text, ha="center", va="center", fontsize=5.4,
                        color="white", fontweight="bold", zorder=4)
        if len(track):
            prediction, reference = track.prediction.iloc[0], track.reference.iloc[0]
            if scale == "logit":
                prediction, reference = _sigmoid(prediction), _sigmoid(reference)
            ax.annotate(f"{100 * prediction:.0f}%", xy=(1.0, y),
                        xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7,
                        fontweight="bold", color=PALETTE["ink"])
            ax.annotate(f"from {100 * reference:.0f}%", xy=(1.0, y),
                        xycoords=("axes fraction", "data"), xytext=(30, 0),
                        textcoords="offset points", va="center", fontsize=5.6,
                        color=PALETTE["ink_muted"])
    ax.set_xscale("log")
    ticks = [1, 8, 31, 91, 366, 1826]
    ax.set_xticks(ticks, ["Treatment", "1 wk", "1 mo", "3 mo", "1 y", "5 y"], fontsize=6.2)
    ax.minorticks_off()
    ax.set_xlim(max(float(part.start_days.max()) * 1.6 + 1, 400), 0.8)
    ax.set_yticks(range(len(outcomes)), [outcome_name(o, short=True) for o in outcomes],
                  fontsize=6.8)
    ax.set_ylim(len(outcomes) - 0.5, -0.75 - step * (min(levels, len(chosen)) - 1) - 0.55)
    ax.annotate("Predicted", xy=(1.0, -0.55), xycoords=("axes fraction", "data"),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=5.6,
                color=PALETTE["ink_muted"])
    if key:
        # Size key (absolute change) and colour key (direction), side by side.
        values = [v for v in (largest / 4, largest / 2, largest) if v > 0]
        unit = " pp" if scale == "risk" else ""
        inset = ax.inset_axes(list(key_box))
        inset.set_axis_off()
        # Lay the key out in points, so circle sizes never overlap their labels.
        fig_width = ax.figure.get_size_inches()[0]
        width = fig_width * ax.get_position().width * key_box[2] * 72
        inset.set_xlim(0, width)
        inset.set_ylim(-1, 1)
        inset.text(0, 0, "Change in the\npredicted risk", ha="right", va="center",
                   fontsize=6, color=PALETTE["ink_muted"], linespacing=1.1)
        cursor = 8.0
        for v in values:
            area = 20 + 520 * size * v / largest
            radius = np.sqrt(area) / 2
            inset.scatter([cursor + radius], [0], s=area, color="#B9BFC8", linewidths=0,
                          clip_on=False)
            inset.text(cursor + 2 * radius + 4, 0, f"{v:.1f}{unit}", va="center",
                       fontsize=6, color=PALETTE["ink"])
            cursor += 2 * radius + 40
        cursor += 6
        for y, (value, label) in zip((0.45, -0.45), ((0.88, "raises risk"),
                                                     (0.12, "lowers risk"))):
            inset.scatter([cursor], [y], s=34, color=RISK_CMAP(value),
                          linewidths=0, clip_on=False)
            inset.text(cursor + 7, y, label, va="center", fontsize=6,
                       color=PALETTE["ink"])
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def figure_patient_tracks(episodes, *, outcomes=None, scale="logit", mark=None):
    """Supplement: one synthetic patient's history read for several complications.

    ``episodes``: :func:`opera.interpretability.attribution_patterns.episode_contributions`.
    Each track is one outcome; circles are the episodes of care that move its
    predicted risk, sized by how much and coloured by direction, at their time
    before treatment. The predicted risk is given at the right, with the risk
    for the same timing of care and average findings.
    """
    from opera.visualization.paper_figures import watermark

    outcomes = outcomes or list(dict.fromkeys(episodes.outcome))
    if scale == "logit":
        # Show the same units as the main figure (panel D): percentage points
        # of predicted risk. Each outcome's log-odds contributions are scaled
        # by its total risk change over its total log-odds change, the linear
        # apportioning used to build the risk-scale episode tables.
        episodes = episodes.copy()
        for outcome, part in episodes.groupby("outcome"):
            prediction = float(part.prediction.iloc[0])
            reference = float(part.reference.iloc[0])
            p, p0 = _sigmoid(prediction), _sigmoid(reference)
            delta = prediction - reference
            factor = (100 * (p - p0) / delta if abs(delta) > 1e-9 else 100 * p * (1 - p))
            index = episodes.outcome == outcome
            episodes.loc[index, "contribution"] = part.contribution * factor
            episodes.loc[index, "prediction"] = p
            episodes.loc[index, "reference"] = p0
        scale = "risk"
    height = 0.55 * len(outcomes) + 2.6
    fig = plt.figure(figsize=(7.2, height))
    ax = fig.add_axes([0.2, 1.05 / height, 0.66, 1 - 1.55 / height])
    axis_height = height - 1.55  # inches
    _tracks(ax, episodes, outcomes, scale=scale, label_top=6, key=True,
            key_box=(0.42, -0.78 / axis_height, 0.58, 0.36 / axis_height))
    # 29 Nov: no in-image title; the caption carries it.
    ax.set_xlabel("Time before the start of treatment", fontsize=7)
    watermark(fig, mark)
    return fig


def _by_domain(frame, domains, value, keys):
    frame = frame.assign(domain=frame.outcome.map(domains))
    return frame.groupby(["domain", *keys])[value].mean().reset_index()


def _cell_grid(ax, shape):
    """White borders between heatmap cells, as in the other paper figures."""
    rows, cols = shape
    for y in range(1, rows):
        ax.axhline(y - 0.5, color="white", lw=1.2)
    for x in range(1, cols):
        ax.axvline(x - 0.5, color="white", lw=1.2)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure_attribution_main(variance_sources, concepts, restrictions, episodes=None, *,
                            domains=None, mark=None):
    """Main text: the model relies on sensible findings, read per complication.

    Rows of A-C are clinical domains. A: the differences in predicted risk
    between patients carried by the timing of care alone (grey) and by each
    source of records. B: change in held-out AUC when the fitted model reads
    only part of the record (column headers: all outcomes). C: change in
    predicted log-odds among the patients with each finding. Sienna and indigo mark effects
    throughout; the other colours identify sources.
    """
    import yaml
    from pathlib import Path

    from opera.interpretability.attribution_patterns import REFERENCE
    from opera.visualization.paper_figures import (
        GAIN_CMAP, RISK_CMAP, SHORT_GROUP, SOURCE_COLORS, watermark)
    from opera.visualization.paper_taxonomy import DISPLAY_GROUPS, outcome_endpoint_groups

    if 'scale' in concepts and len(concepts) and not concepts.scale.eq('logit').all():
        raise ValueError('Odds-ratio attribution displays require logit-scale concept summaries')
    # Recent-window checks have their own plate; the main figure keeps one of them, the
    # last 7 and 28 days hidden, beside the six input restrictions (30 Nov).
    restrictions = restrictions.loc[
        ~restrictions.restriction.str.fullmatch(r"Last (14|21) days hidden")].copy()
    domains = domains or outcome_endpoint_groups()
    order = [d for d in yaml.safe_load(Path(DISPLAY_GROUPS).read_text())
             if d in set(variance_sources.outcome.map(domains))]
    names = [SHORT_GROUP.get(d, d) for d in order]
    rows = np.arange(len(order))
    # 30 Nov: one top edge for A-C with their headings side by side; tick labels, the
    # B headers and the C finding names go underneath, the colour bar to the right of C
    # and the source legend in two rows under A-B, so little space is left empty.
    fig = plt.figure(figsize=(11.5, 5.0))
    top = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.4, 2.8], wspace=0.07,
                          left=0.155, right=0.935, top=0.885, bottom=0.40)
    title_y = 0.955

    # A: sources of the differences between patients.
    ax = fig.add_subplot(top[0])
    shares = _by_domain(variance_sources, domains, "share", ["group"]).pivot_table(
        index="domain", columns="group", values="share").reindex(order) * 100
    colors = {REFERENCE: REFERENCE_COLOR,
              **{k: v for k, v in SOURCE_COLORS.items() if k != "Other"}}
    shares = shares.reindex(columns=[n for n in colors if n in shares])
    signed_shares = shares.div(shares.abs().sum(axis=1).replace(0, np.nan), axis=0) * 100
    left = np.zeros(len(order))
    for name, color in colors.items():
        if name in shares:
            signed = signed_shares[name].fillna(0).to_numpy()
            values = np.abs(signed)
            bars = ax.barh(rows, values, left=left, color=color, height=0.8, lw=0.5, edgecolor="white")
            for bar, value in zip(bars, signed):
                if value < 0:
                    bar.set_hatch("////")
                    bar.set_edgecolor(PALETTE["ink"])
                    bar.set_linewidth(0.3)
            left += values
    ax.set_yticks(rows, names, fontsize=7)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=6.5, length=2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Contribution magnitude (%)", fontsize=7)
    ax.grid(False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # B: discrimination without each part of the record.
    bx = fig.add_subplot(top[1])
    names_b = list(dict.fromkeys(restrictions.restriction))
    grid_b = (restrictions.loc[restrictions.group != "All outcomes"]
              .pivot_table(index="group", columns="restriction", values="mean_delta")
              .reindex(index=order, columns=names_b)) * 100
    limit_b = max(0.5, float(np.nanmax(np.abs(grid_b.to_numpy()))))
    bx.imshow(grid_b.to_numpy(float), cmap=GAIN_CMAP, norm=TwoSlopeNorm(0, -limit_b, limit_b),
              aspect="auto", interpolation="nearest")
    for (i, j), value in np.ndenumerate(grid_b.to_numpy(float)):
        if np.isfinite(value):
            bx.text(j, i, f"{value:.1f}".replace("-", "−"), ha="center", va="center",
                    fontsize=5.8, color="white" if abs(value) > 0.6 * limit_b else PALETTE["ink"])
    short = RESTRICTION_SHORT
    overall = (restrictions.loc[restrictions.group == "All outcomes"]
               .set_index("restriction").mean_delta * 100)
    heads = [f"{short.get(n, textwrap.fill(n, 8))}\n{overall.get(n, np.nan):.1f}"
             .replace("-", "−") for n in names_b]
    bx.set_xticks(range(len(names_b)), heads, fontsize=5.6)
    bx.tick_params(axis="x", length=0)
    bx.set_yticks([])
    _cell_grid(bx, grid_b.shape)
    bx.set_xlabel("Δ time-dependent AUC ×100 (second line: all outcomes)", fontsize=7)

    # C: findings and the risks they raise, columns grouped by source.
    cx = fig.add_subplot(top[2])
    group_order = ["Laboratory", "Pathology", "Diagnoses", "Medication"]
    labels = (concepts.drop_duplicates("label")
              .assign(rank=lambda d: d.group.map({g: i for i, g in enumerate(group_order)}))
              .sort_values("rank", kind="stable"))
    findings, dropped = _estimated_findings(concepts, list(labels.label))
    group_of = dict(zip(labels.label, labels.group))
    grid_c = _by_domain(concepts, domains, "mean_pp", ["label"]).pivot_table(
        index="domain", columns="label", values="mean_pp").reindex(index=order, columns=findings)
    limit_c = (max(0.05, float(np.nanquantile(np.abs(grid_c.to_numpy()), 0.97)))
               if findings else 0.05)
    display_c = grid_c.to_numpy(float) if findings else np.full((len(order), 1), np.nan)
    image = cx.imshow(np.ma.masked_invalid(display_c), cmap=RISK_CMAP,
                      norm=TwoSlopeNorm(0, -limit_c, limit_c), aspect="auto",
                      interpolation="nearest")
    _cell_grid(cx, grid_c.shape)
    groups_c = [group_of.get(f) for f in findings]
    edges = [0] + [j for j in range(1, len(findings)) if groups_c[j] != groups_c[j - 1]] + [
        len(findings)]
    for j in edges[1:-1]:
        cx.axvline(j - 0.5, color="white", lw=4)
    cx.set_xticks(range(len(findings)), findings,
                  fontsize=6, rotation=90)
    cx.tick_params(axis="x", length=0, pad=11)
    cx.set_yticks([])
    # Source headers just above the finding labels, in the source colour.
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    label_top = cx.get_position().y0 - 0.013  # source rules between the heatmap and its labels
    if not findings:
        cx.text(0.5, 0.5, "Named findings unavailable\nCode-mapping review pending",
                transform=cx.transAxes, ha="center", va="center", fontsize=8,
                color=PALETTE["ink"])
    for start, stop in (zip(edges[:-1], edges[1:]) if findings else []):
        group = groups_c[start]
        color = SOURCE_COLORS.get(group, PALETTE["ink"])
        fx0 = inv.transform(cx.transData.transform((start - 0.45, 0)))[0]
        fx1 = inv.transform(cx.transData.transform((stop - 0.55, 0)))[0]
        fig.add_artist(plt.Line2D([fx0, fx1], [label_top] * 2, color=color, lw=2,
                                  solid_capstyle="butt", transform=fig.transFigure))
        # Source names already appear in the shared legend. In narrow groups,
        # repeated words collide; the matching colour rule identifies the span.
    position = cx.get_position()
    cax = fig.add_axes([position.x1 + 0.008, position.y0 + 0.1 * position.height,
                        0.009, 0.8 * position.height])
    # The scale saturates at the 97th percentile of |effect|; arrow ends mark larger cells.
    bar = fig.colorbar(image, cax=cax, orientation="vertical", extend="both", extendfrac=0.05)
    # Values are mean changes in log-odds (comparable across outcomes with
    # different base rates); labelled as the odds ratios they correspond to.
    bar.set_label("Odds ratio with the finding (model)", fontsize=6.4)
    bar.ax.tick_params(labelsize=5.8)
    bar.ax.yaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
    bar.ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"×{np.exp(v):.2f}"))
    bar.outline.set_visible(False)
    fig.canvas.draw()
    def _outer_left(axis):  # house style: label at the panel's outer left edge (30 Nov)
        box = axis.yaxis.get_tightbbox(fig.canvas.get_renderer())
        x = axis.bbox.x0 if box is None or box.width == 0 else min(axis.bbox.x0, box.x0)
        return x / fig.bbox.width
    for x0, letter, text in ((_outer_left(ax), "A", "Sources"),
                             (_outer_left(bx), "B", "Inputs removed"),
                             (_outer_left(cx), "C", "Findings and predicted risks")):
        heading_y = title_y
        _fig_heading(fig, x0, heading_y, letter, text)
    fig.legend(handles=[Patch(color=c, label="Timing of care alone" if n == REFERENCE else n)
                        for n, c in colors.items()],
               loc="upper center", bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1) / 2, 0.335),
               ncol=2,
               frameon=False, fontsize=6.2, handlelength=1.0, labelspacing=0.35)

    fig.dropped_concepts = dropped
    watermark(fig, mark)
    return fig



def figure_attribution_main_portrait(variance_sources, concepts, restrictions, episodes=None, *,
                                     domains=None, mark=None):
    """Figure 8 flipped to a portrait page (30 Nov): clinical domains are the shared columns of
    A (source shares as stacked columns), B (input restrictions as rows) and C (findings as
    rows, names readable horizontally, grouped by source with a colour rule at the left)."""
    import yaml
    from pathlib import Path

    from opera.interpretability.attribution_patterns import REFERENCE
    from opera.visualization.paper_figures import (
        GAIN_CMAP, RISK_CMAP, SHORT_GROUP, SOURCE_COLORS, watermark)
    from opera.visualization.paper_taxonomy import DISPLAY_GROUPS, outcome_endpoint_groups

    if 'scale' in concepts and len(concepts) and not concepts.scale.eq('logit').all():
        raise ValueError('Odds-ratio attribution displays require logit-scale concept summaries')
    restrictions = restrictions.loc[
        ~restrictions.restriction.str.fullmatch(r"Last (14|21) days hidden")].copy()
    domains = domains or outcome_endpoint_groups()
    order = [d for d in yaml.safe_load(Path(DISPLAY_GROUPS).read_text())
             if d in set(variance_sources.outcome.map(domains))]
    names = [SHORT_GROUP.get(d, d) for d in order]
    cols = np.arange(len(order))

    group_order = ["Laboratory", "Pathology", "Diagnoses", "Medication"]
    labels = (concepts.drop_duplicates("label")
              .assign(rank=lambda d: d.group.map({g: i for i, g in enumerate(group_order)}))
              .sort_values("rank", kind="stable"))
    findings, dropped = _estimated_findings(concepts, list(labels.label))
    group_of = dict(zip(labels.label, labels.group))
    names_b = list(dict.fromkeys(restrictions.restriction))

    # Heights in inches: A bars, B one row per restriction, C one row per finding.
    width = 6.6
    h_a, row = 1.3, 0.17
    h_b, h_c = row * len(names_b), row * max(1, len(findings))
    gap_head, gap = 0.95, 0.36  # head room holds the domain names above A
    h_xlab = 0.85  # domain names under C
    height = gap_head + h_a + gap + h_b + gap + h_c + h_xlab
    fig = plt.figure(figsize=(width, height))
    left, right = 0.30, 0.86
    def axes_at(top_in, h_in):
        return fig.add_axes([left, 1 - (top_in + h_in) / height, right - left, h_in / height])

    y = gap_head
    ax = axes_at(y, h_a); y += h_a + gap
    bx = axes_at(y, h_b); y += h_b + gap
    cx = axes_at(y, h_c)

    # A: stacked columns of source shares (absolute shares sum to 100%).
    shares = _by_domain(variance_sources, domains, "share", ["group"]).pivot_table(
        index="domain", columns="group", values="share").reindex(order) * 100
    colors = {REFERENCE: REFERENCE_COLOR, **{k: v for k, v in SOURCE_COLORS.items() if k != "Other"}}
    shares = shares.reindex(columns=[n for n in colors if n in shares])
    signed = shares.div(shares.abs().sum(axis=1).replace(0, np.nan), axis=0) * 100
    bottom = np.zeros(len(order))
    for name, color in colors.items():
        if name in signed:
            v = signed[name].fillna(0).to_numpy()
            bars = ax.bar(cols, np.abs(v), bottom=bottom, color=color, width=0.8, lw=0.5, edgecolor="white")
            for bar, value in zip(bars, v):
                if value < 0:
                    bar.set_hatch("////"); bar.set_edgecolor(PALETTE["ink"]); bar.set_linewidth(0.3)
            bottom += np.abs(v)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(axis="y", labelsize=6.5, length=2)
    # rotation_mode="anchor": the label's end, not its box, sits on the column centre.
    ax.set_xticks(cols, names, rotation=55, ha="left", va="bottom", rotation_mode="anchor", fontsize=6.8)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("Contribution\nmagnitude (%)", fontsize=7)
    ax.grid(False)
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    leg = ax.legend(handles=[Patch(color=c, label="Timing of care alone" if n == REFERENCE else n)
                             for n, c in reversed(list(colors.items()))],  # top-down, as stacked
                    loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, frameon=False,
                    fontsize=6.2, handlelength=1.0, labelspacing=0.3, borderaxespad=0,
                    title="Data source", title_fontsize=6.6, alignment="left")

    # B: restrictions (rows) x domains (columns).
    grid_b = (restrictions.loc[restrictions.group != "All outcomes"]
              .pivot_table(index="restriction", columns="group", values="mean_delta")
              .reindex(index=names_b, columns=order)) * 100
    limit_b = max(0.5, float(np.nanmax(np.abs(grid_b.to_numpy()))))
    bx.imshow(grid_b.to_numpy(float), cmap=GAIN_CMAP, norm=TwoSlopeNorm(0, -limit_b, limit_b),
              aspect="auto", interpolation="nearest")
    for (i, j), value in np.ndenumerate(grid_b.to_numpy(float)):
        if np.isfinite(value):
            bx.text(j, i, f"{value:.1f}".replace("-", "−"), ha="center", va="center", fontsize=5.6,
                    color="white" if abs(value) > 0.6 * limit_b else PALETTE["ink"])
    overall = (restrictions.loc[restrictions.group == "All outcomes"]
               .set_index("restriction").mean_delta * 100)
    # Full restriction names: the portrait layout has room for them at the left.
    bx.set_yticks(range(len(names_b)),
                  [re.sub(r"^Last (\d+) days hidden$", r"Without last \1 days", n) for n in names_b],
                  fontsize=6.6)
    bx.set_xticks([])
    bx.tick_params(axis="y", length=0)
    _cell_grid(bx, grid_b.shape)
    # The all-outcome average as one extra column, set apart by a gap but in the same cells.
    fig.canvas.draw()
    bpos = bx.get_position()
    col_w = bpos.width / len(order)
    ball = fig.add_axes([bpos.x1 + 0.35 * col_w, bpos.y0, col_w, bpos.height])
    all_vals = np.array([[overall.get(n, np.nan)] for n in names_b])
    ball.imshow(all_vals, cmap=GAIN_CMAP, norm=TwoSlopeNorm(0, -limit_b, limit_b), aspect="auto",
                interpolation="nearest")
    for i, value in enumerate(all_vals[:, 0]):
        if np.isfinite(value):
            ball.text(0, i, f"{value:.1f}".replace("-", "−"), ha="center", va="center", fontsize=5.6,
                      color="white" if abs(value) > 0.6 * limit_b else PALETTE["ink"])
    _cell_grid(ball, all_vals.shape)
    ball.set_xticks([0], ["All\noutcomes"], fontsize=6.4)
    ball.xaxis.tick_top()
    ball.tick_params(axis="both", length=0)
    ball.set_yticks([])
    for spine in ball.spines.values():
        spine.set_visible(False)

    # C: findings (rows) x domains (columns).
    grid_c = _by_domain(concepts, domains, "mean_pp", ["label"]).pivot_table(
        index="label", columns="domain", values="mean_pp").reindex(index=findings, columns=order)
    limit_c = max(0.05, float(np.nanquantile(np.abs(grid_c.to_numpy()), 0.97))) if findings else 0.05
    image = cx.imshow(np.ma.masked_invalid(grid_c.to_numpy(float)), cmap=RISK_CMAP,
                      norm=TwoSlopeNorm(0, -limit_c, limit_c), aspect="auto", interpolation="nearest")
    _cell_grid(cx, grid_c.shape)
    groups_c = [group_of.get(f) for f in findings]
    edges = [0] + [i for i in range(1, len(findings)) if groups_c[i] != groups_c[i - 1]] + [len(findings)]
    for i in edges[1:-1]:
        cx.axhline(i - 0.5, color="white", lw=4)
    cx.set_yticks(range(len(findings)), findings, fontsize=6.4)
    cx.tick_params(axis="y", length=0, pad=8)
    cx.set_xticks(cols, names, rotation=55, ha="right", va="top", rotation_mode="anchor", fontsize=6.8)
    cx.tick_params(axis="x", length=0)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    xr = inv.transform(cx.transAxes.transform((0, 0)))[0] - 0.006
    for start, stop in zip(edges[:-1], edges[1:]):
        color = SOURCE_COLORS.get(groups_c[start], PALETTE["ink"])
        y0 = inv.transform(cx.transData.transform((0, start - 0.45)))[1]
        y1 = inv.transform(cx.transData.transform((0, stop - 0.55)))[1]
        fig.add_artist(plt.Line2D([xr, xr], [y0, y1], color=color, lw=2.2, solid_capstyle="butt",
                                  transform=fig.transFigure))
    pos = cx.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.25 * pos.height, 0.016, 0.5 * pos.height])
    bar = fig.colorbar(image, cax=cax, orientation="vertical", extend="both", extendfrac=0.05)
    bar.set_label("Odds ratio with the finding (model)", fontsize=6.4)
    bar.ax.tick_params(labelsize=5.8)
    bar.ax.yaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
    bar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"×{np.exp(v):.2f}"))
    bar.outline.set_visible(False)

    renderer = fig.canvas.get_renderer()
    def outer_left(axis):
        box = axis.yaxis.get_tightbbox(renderer)
        x = axis.bbox.x0 if box is None or box.width == 0 else min(axis.bbox.x0, box.x0)
        return x / fig.bbox.width
    x_label = min(outer_left(a) for a in (ax, bx, cx))
    for axis, letter, text, extra in ((ax, "A", "Sources", 0.76), (bx, "B", "Inputs removed", 0.10),
                                      (cx, "C", "Findings and predicted risks", 0.10)):
        _fig_heading(fig, x_label, axis.get_position().y1 + extra / height, letter, text, va="bottom")
    fig.dropped_concepts = dropped
    watermark(fig, mark)
    return fig

__all__ = ["figure_attribution_atlas", "figure_attribution_main", "figure_attribution_main_portrait", "figure_attribution_structure",
           "figure_patient_tracks",
           "outcome_name"]
