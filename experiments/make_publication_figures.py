from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "experiments" / "summary"
OUTPUT_DIR = ROOT / "experiments" / "publication_figures"


COLORS = {
    "main_gru": "#0072B2",
    "tcn": "#D55E00",
    "histgb": "#D55E00",
    "logreg": "#666666",
    "secondary": "#BDBDBD",
    "grid": "#E6E6E6",
    "text": "#1A1A1A",
    "axis": "#333333",
    "heatmap_light": "#F7FBFF",
    "heatmap_dark": "#2166AC",
    "return": "#666666",
    "risk": "#0072B2",
    "state_bear": "#1A1A1A",
    "state_neutral": "#777777",
    "state_bull": "#BDBDBD",
}


METHOD_ORDER = ["GRU", "TCN-96x4", "LSTM", "TCN-64x3", "TCN-128x3", "Transformer-2L"]
METHOD_LABELS = {
    "GRU": "Main GRU",
    "TCN-96x4": "TCN-96x4",
    "LSTM": "Vanilla LSTM",
    "TCN-64x3": "TCN-64x3",
    "TCN-128x3": "TCN-128x3",
    "Transformer-2L": "Transformer-2L",
}

FIG3_METHOD_ORDER = [
    "HistGB + post-proc.",
    "GRU",
    "Logreg + post-proc.",
    "TCN-96x4",
    "Transformer-2L",
]
FIG3_METHOD_LABELS = {
    "HistGB + post-proc.": "HistGB + PP",
    "GRU": "Main GRU",
    "Logreg + post-proc.": "LogReg + PP",
    "TCN-96x4": "TCN-96x4",
    "Transformer-2L": "Transformer-2L",
}
FIG3_COLUMNS = [
    ("macro_f1", "Label fit\nMacro-F1", "higher"),
    ("daily_switch_rate", "Stability\nswitches/day ↓", "lower"),
    ("risk_order_rate", "Raw risk\nordering", "higher"),
    ("significant_risk_layering_rate", "Nominal risk\nlayering", "higher"),
]
FIG3_COLUMNS = [
    ("macro_f1", "Label fit\nMacro-F1", "higher"),
    ("daily_switch_rate", "Stability\nswitches/day\nlower better", "lower"),
    ("risk_order_rate", "Raw risk\nordering", "higher"),
    ("significant_risk_layering_rate", "Nominal risk\nlayering", "higher"),
]

FIG4_SOURCE_ORDER = ["proxy_label", "logreg_postproc", "main_gru"]
FIG4_SOURCE_LABELS = {
    "proxy_label": "Proxy label",
    "logreg_postproc": "LogReg + PP",
    "main_gru": "Main GRU",
}
FIG4_STATE_ORDER = ["bear", "neutral", "bull"]
FIG4_STATE_LABELS = ["Bear", "Neutral", "Bull"]
FIG4_PERIOD_LABELS = {
    "2025-H1": "2025-H1",
    "2025-H2": "2025-H2",
    "2026-H1": "2026-YTD",
}

FIG5_METHOD_ORDER = [
    "Proxy label",
    "LogReg + post-proc.",
    "HistGB + post-proc.",
    "Main GRU",
    "TCN-96x4",
]
FIG5_METHOD_LABELS = {
    "Proxy label": "Proxy label",
    "LogReg + post-proc.": "LogReg + PP",
    "HistGB + post-proc.": "HistGB + PP",
    "Main GRU": "Main GRU",
    "TCN-96x4": "TCN-96x4",
}
FIG5_STYLES = {
    "Main GRU": {"color": COLORS["main_gru"], "marker": "o", "linestyle": "-", "linewidth": 1.2, "zorder": 4},
    "HistGB + post-proc.": {"color": COLORS["histgb"], "marker": "D", "linestyle": "-", "linewidth": 1.2, "zorder": 4},
    "LogReg + post-proc.": {"color": COLORS["logreg"], "marker": "s", "linestyle": "--", "linewidth": 0.75, "zorder": 3},
    "Proxy label": {"color": COLORS["secondary"], "marker": "o", "linestyle": "-.", "linewidth": 0.75, "zorder": 2},
    "TCN-96x4": {"color": "#8C8C8C", "marker": "^", "linestyle": ":", "linewidth": 0.75, "zorder": 2},
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "figure.dpi": 150,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "text.color": COLORS["text"],
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": COLORS["axis"],
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _parse_sig_rate(value: str | float | int | None) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value)
    if "/" not in text:
        return None
    try:
        numerator, rest = text.split("/", 1)
        denominator = rest.split()[0]
        return float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return None


def _load_fig2_data() -> pd.DataFrame:
    backbone_path = SUMMARY_DIR / "btc_temporal_backbone_comparison_with_transformer.csv"
    semantic_path = SUMMARY_DIR / "tables" / "semantic_consistency.csv"

    frame = pd.read_csv(backbone_path)
    semantic = pd.read_csv(semantic_path)

    semantic_map = {
        "GRU": "Main GRU",
        "LSTM": "Vanilla LSTM",
        "TCN-96x4": "TCN-96x4",
        "Transformer-2L": "Transformer-2L",
    }
    semantic_btc = semantic[semantic["Asset"].eq("BTC")].copy()
    rates = {
        row["Method"]: _parse_sig_rate(row["Sig. risk checks"])
        for _, row in semantic_btc.iterrows()
    }

    frame["display"] = frame["model"].map(METHOD_LABELS).fillna(frame["model"])
    frame["semantic_method"] = frame["model"].map(semantic_map)
    frame["sig_risk_rate"] = frame["semantic_method"].map(rates)
    frame["duration_hours"] = frame["avg_state_duration_bars"]
    return frame.set_index("model").loc[METHOD_ORDER].reset_index()


def _load_fig2_seed_uncertainty() -> dict[str, dict[str, float]]:
    groups = {
        "GRU": ("gru", "main_gru"),
        "TCN-96x4": ("tcn96", "main_tcn"),
    }
    stats: dict[str, dict[str, float]] = {}
    main_frame = pd.read_csv(SUMMARY_DIR / "btc_temporal_backbone_comparison_with_transformer.csv")

    for model, (folder, method) in groups.items():
        values: list[dict[str, float]] = []
        main_row = main_frame[main_frame["model"].eq(model)].iloc[0]
        values.append(
            {
                "macro_f1": float(main_row["macro_f1"]),
                "daily_switch_rate": float(main_row["daily_switch_rate"]),
            }
        )
        for metrics_path in (ROOT / "experiments" / "robustness_5seed" / folder).glob("seed_*/metrics.csv"):
            stability_path = metrics_path.parent / "stability.csv"
            if not stability_path.exists():
                continue
            metrics = pd.read_csv(metrics_path).iloc[0]
            if str(metrics.get("method", "")) != method:
                continue
            stability = pd.read_csv(stability_path).iloc[0]
            values.append(
                {
                    "macro_f1": float(metrics["macro_f1"]),
                    "daily_switch_rate": float(stability["daily_switch_rate"]),
                }
            )

        df = pd.DataFrame(values).drop_duplicates()
        stats[model] = {
            "n": int(len(df)),
            "macro_f1_mean": float(df["macro_f1"].mean()),
            "macro_f1_std": float(df["macro_f1"].std(ddof=1)),
            "daily_switch_rate_mean": float(df["daily_switch_rate"].mean()),
            "daily_switch_rate_std": float(df["daily_switch_rate"].std(ddof=1)),
        }
    return stats


def _method_style(model: str) -> dict[str, object]:
    if model == "GRU":
        return {"color": COLORS["main_gru"], "marker": "o", "filled": True}
    if model == "TCN-96x4":
        return {"color": COLORS["tcn"], "marker": "D", "filled": True}
    if model.startswith("TCN-"):
        return {"color": COLORS["secondary"], "marker": "s", "filled": False}
    if model == "Transformer-2L":
        return {"color": COLORS["secondary"], "marker": "^", "filled": False}
    return {"color": COLORS["secondary"], "marker": "o", "filled": False}


def _draw_point(
    ax: plt.Axes,
    value: float,
    y: int,
    model: str,
    xerr: float | None = None,
) -> None:
    style = _method_style(model)
    color = str(style["color"])
    marker = str(style["marker"])
    filled = bool(style["filled"])
    ax.errorbar(
        value,
        y,
        xerr=xerr,
        fmt=marker,
        markersize=4.8 if filled else 4.2,
        color=color,
        ecolor=COLORS["axis"],
        elinewidth=0.6,
        capsize=2 if xerr is not None else 0,
        capthick=0.6,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markeredgewidth=0.7,
        zorder=4 if filled else 3,
    )


def _format_metric_axis(ax: plt.Axes, panel: str, xlabel: str, xlim: tuple[float, float]) -> None:
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    ax.xaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    ax.text(0.01, 0.98, panel, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(COLORS["axis"])
    ax.tick_params(width=0.6, length=2.5)


def make_fig2_temporal_backbones() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig2_data()
    uncertainty = _load_fig2_seed_uncertainty()
    y_positions = list(range(len(frame)))

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.15), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.93, bottom=0.15, wspace=0.25)

    metric_specs = [
        ("macro_f1", "Macro-F1", (0.56, 0.71), "a"),
        ("daily_switch_rate", "Switches/day", (0.45, 0.80), "b"),
        ("sig_risk_rate", "Sig. risk checks (%)", (40, 82), "c"),
    ]

    for ax, (column, label, xlim, panel) in zip(axes, metric_specs):
        for y, row in zip(y_positions, frame.itertuples(index=False)):
            value = getattr(row, column)
            if pd.isna(value):
                continue
            plot_value = float(value) * 100.0 if column == "sig_risk_rate" else float(value)
            xerr = None
            if row.model in uncertainty and column == "macro_f1":
                xerr = uncertainty[row.model]["macro_f1_std"]
            elif row.model in uncertainty and column == "daily_switch_rate":
                xerr = uncertainty[row.model]["daily_switch_rate_std"]
            _draw_point(ax, plot_value, y, row.model, xerr=xerr)

        _format_metric_axis(ax, panel, label, xlim)
        ax.set_ylim(-0.5, len(frame) - 0.5)
        ax.invert_yaxis()

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(frame["display"])
    for tick_label, model in zip(axes[0].get_yticklabels(), frame["model"]):
        if model == "GRU":
            tick_label.set_color(COLORS["main_gru"])
            tick_label.set_fontweight("bold")
        elif model == "TCN-96x4":
            tick_label.set_color(COLORS["tcn"])
            tick_label.set_fontweight("bold")
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)

    gru = frame[frame["model"].eq("GRU")].iloc[0]
    tcn = frame[frame["model"].eq("TCN-96x4")].iloc[0]
    delta_f1 = tcn["macro_f1"] - gru["macro_f1"]
    delta_switch = tcn["daily_switch_rate"] - gru["daily_switch_rate"]
    delta_sem = (tcn["sig_risk_rate"] - gru["sig_risk_rate"]) * 100
    pdf_path = OUTPUT_DIR / "Fig2_publication.pdf"
    png_path = OUTPUT_DIR / "Fig2_publication.png"
    meta_path = OUTPUT_DIR / "Fig2_publication_meta.json"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig2",
        "title": "Temporal backbone metric dot-plot comparison on BTCUSDT",
        "core_judgment": "TCN-96x4 improves proxy-label fit but increases path churn and has weaker significant risk-layering than Main GRU.",
        "source_files": [
            str(SUMMARY_DIR / "btc_temporal_backbone_comparison_with_transformer.csv"),
            str(SUMMARY_DIR / "tables" / "semantic_consistency.csv"),
            str(ROOT / "experiments" / "robustness_5seed"),
        ],
        "outputs": {
            "pdf": str(pdf_path),
            "png": str(png_path),
        },
        "style_baseline": "Nature / Scientific Reports visual house style with IEEE/ICML export constraints.",
        "style_settings": {
            "font_family": "Arial",
            "font_fallbacks": ["Helvetica", "DejaVu Sans"],
            "figure_size_inches": [7.16, 3.45],
            "axis_label_size_pt": 7,
            "tick_label_size_pt": 6,
            "axis_line_width_pt": 0.6,
            "grid_line_width_pt": 0.3,
            "main_gru_color": COLORS["main_gru"],
            "focal_challenger_color": COLORS["tcn"],
            "error_bars": "Seed-level standard deviation for Main GRU and TCN-96x4 only.",
        },
        "visual_strategy": [
            "Use three aligned metric panels instead of a scatter map or dual-axis bar chart.",
            "Share the method axis across panels so comparisons remain regular.",
            "Separate Macro-F1, switching, and significant-risk checks to avoid dual-axis clutter.",
            "Highlight Main GRU and TCN-96x4; keep other temporal backbones as hollow gray context.",
        ],
        "seed_uncertainty": uncertainty,
        "key_values": {
            "Main GRU": {
                "macro_f1": float(gru["macro_f1"]),
                "daily_switch_rate": float(gru["daily_switch_rate"]),
                "avg_duration_hours": float(gru["duration_hours"]),
                "sig_risk_rate": float(gru["sig_risk_rate"]),
            },
            "TCN-96x4": {
                "macro_f1": float(tcn["macro_f1"]),
                "daily_switch_rate": float(tcn["daily_switch_rate"]),
                "avg_duration_hours": float(tcn["duration_hours"]),
                "sig_risk_rate": float(tcn["sig_risk_rate"]),
            },
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "pdf": str(pdf_path),
        "png": str(png_path),
        "meta": str(meta_path),
    }


def _load_fig3_data() -> pd.DataFrame:
    tradeoff_path = SUMMARY_DIR / "btc_extended_candidate_tradeoff.csv"

    frame = pd.read_csv(tradeoff_path)
    frame = frame[frame["model"].isin(FIG3_METHOD_ORDER)].copy()
    frame["display"] = frame["model"].map(FIG3_METHOD_LABELS)
    return frame.set_index("model").loc[FIG3_METHOD_ORDER].reset_index()


def _rank_fig3_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    ranks = pd.DataFrame(index=frame["model"])
    for column, _, direction in FIG3_COLUMNS:
        ascending = direction == "lower"
        ranks[column] = frame.set_index("model")[column].rank(method="min", ascending=ascending)
    return ranks


def _format_fig3_value(column: str, value: float) -> str:
    if column == "macro_f1":
        return f"{value:.3f}"
    if column == "daily_switch_rate":
        return f"{value:.2f}"
    if column in {"risk_order_rate", "significant_risk_layering_rate"}:
        return f"{value * 100:.1f}%"
    return f"{value:.2f}"


def make_fig3_ranking_reversal() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig3_data()
    ranks = _rank_fig3_metrics(frame)
    max_rank = int(ranks.max().max())
    score = (max_rank + 1 - ranks.to_numpy(dtype=float)) / max_rank
    score = np.ma.masked_invalid(score)

    cmap = LinearSegmentedColormap.from_list(
        "apin_rank_blue",
        [COLORS["heatmap_light"], "#D9EAF7", "#75AADB", COLORS["heatmap_dark"]],
    )
    cmap.set_bad("#FAFAFA")

    fig, ax = plt.subplots(figsize=(7.16, 2.75), constrained_layout=False)
    fig.subplots_adjust(left=0.20, right=0.985, top=0.82, bottom=0.06)
    ax.imshow(score, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    xlabels = [label for _, label, _ in FIG3_COLUMNS]
    ylabels = frame["display"].tolist()
    ax.set_xticks(range(len(FIG3_COLUMNS)))
    ax.set_xticklabels(xlabels)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=5)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels)
    ax.tick_params(top=False, bottom=False, left=False, right=False, length=0)

    for i, row in frame.iterrows():
        for j, (column, _, _) in enumerate(FIG3_COLUMNS):
            raw_value = row[column]
            if pd.isna(raw_value):
                ax.text(
                    j,
                    i,
                    "n/a",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="#777777",
                )
                continue
            rank = int(ranks.loc[row["model"], column])
            value = _format_fig3_value(column, float(raw_value))
            text_color = "white" if score[i, j] > 0.68 else COLORS["text"]
            ax.text(
                j,
                i - 0.06,
                f"{rank}",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                j,
                i + 0.22,
                value,
                ha="center",
                va="center",
                fontsize=6.3,
                color=text_color,
            )

    for tick_label, model in zip(ax.get_yticklabels(), frame["model"]):
        if model == "HistGB + post-proc.":
            tick_label.set_color(COLORS["histgb"])
            tick_label.set_fontweight("bold")
        elif model == "GRU":
            tick_label.set_color(COLORS["main_gru"])
            tick_label.set_fontweight("bold")

    ax.set_xlim(-0.5, len(FIG3_COLUMNS) - 0.5)

    ax.set_xticks([x - 0.5 for x in range(1, len(FIG3_COLUMNS))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(ylabels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(COLORS["axis"])

    pdf_path = OUTPUT_DIR / "Fig3_publication.pdf"
    png_path = OUTPUT_DIR / "Fig3_publication.png"
    meta_path = OUTPUT_DIR / "Fig3_publication_meta.json"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig3",
        "title": "BTCUSDT extended-pool ranking reversal heatmap",
        "core_judgment": "The proxy-label fit winner and the semantic-layering winner are different methods.",
        "source_files": [
            str(SUMMARY_DIR / "btc_extended_candidate_tradeoff.csv"),
        ],
        "outputs": {
            "pdf": str(pdf_path),
            "png": str(png_path),
        },
        "style_baseline": "Nature / Scientific Reports rank heatmap with restrained sequential shading.",
        "ranking_rule": {
            "macro_f1": "higher is better",
            "daily_switch_rate": "lower is better",
            "risk_order_rate": "higher is better",
            "significant_risk_layering_rate": "higher is better",
        },
        "highlighted_methods": {
            "HistGB + PP": "Proxy-label fit and smoothness focal row, indicated by colored bold row label.",
            "Main GRU": "Nominal semantic-layering focal row, indicated by colored bold row label.",
        },
        "rank_table": ranks.reset_index().to_dict(orient="records"),
        "value_table": frame.to_dict(orient="records"),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "pdf": str(pdf_path),
        "png": str(png_path),
        "meta": str(meta_path),
    }


def _load_fig4_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    return_path = SUMMARY_DIR / "btc_economic_meaning_extended" / "by_period_summary.csv"
    risk_path = SUMMARY_DIR / "btc_risk_state_semantics_extended" / "by_period_summary.csv"

    return_df = pd.read_csv(return_path)
    risk_df = pd.read_csv(risk_path)
    return_df = return_df[return_df["source"].isin(FIG4_SOURCE_ORDER)].copy()
    risk_df = risk_df[risk_df["source"].isin(FIG4_SOURCE_ORDER)].copy()
    for frame in (return_df, risk_df):
        frame["source"] = pd.Categorical(frame["source"], categories=FIG4_SOURCE_ORDER, ordered=True)
        frame["state_label"] = pd.Categorical(frame["state_label"], categories=FIG4_STATE_ORDER, ordered=True)
    return return_df, risk_df


def _fig4_matrix(frame: pd.DataFrame, source: str, metric: str) -> pd.DataFrame:
    subset = frame[frame["source"].eq(source)].copy()
    matrix = subset.pivot(index="period", columns="state_label", values=metric)
    periods = [period for period in FIG4_PERIOD_LABELS if period in matrix.index]
    matrix = matrix.reindex(index=periods, columns=FIG4_STATE_ORDER)
    matrix.index = [FIG4_PERIOD_LABELS[p] for p in periods]
    matrix.columns = FIG4_STATE_LABELS
    return matrix


def _annotate_heatmap(ax: plt.Axes, matrix: pd.DataFrame, image: mpl.image.AxesImage) -> None:
    norm = image.norm
    cmap = image.cmap
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]
            if pd.isna(value):
                continue
            rgba = cmap(norm(float(value)))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            color = "white" if luminance < 0.48 else COLORS["text"]
            ax.text(
                j,
                i,
                f"{float(value) * 100:.1f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color=color,
            )


def make_fig4_semantic_panels() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    return_df, risk_df = _load_fig4_frames()
    return_metric = "future_return_72_mean"
    risk_metric = "future_vol_24_mean"

    return_abs = 0.02
    risk_min = 0.003
    risk_max = 0.008

    return_cmap = LinearSegmentedColormap.from_list(
        "apin_return_diverging",
        ["#2B6C9C", "#F7F7F7", "#B2182B"],
    )
    risk_cmap = LinearSegmentedColormap.from_list(
        "apin_risk_seq",
        ["#FFF7BC", "#FEC44F", "#D95F0E", "#8C2D04"],
    )

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.905, top=0.90, bottom=0.105, wspace=0.12, hspace=0.18)

    return_images = []
    risk_images = []
    for col_idx, source in enumerate(FIG4_SOURCE_ORDER):
        return_matrix = _fig4_matrix(return_df, source, return_metric)
        risk_matrix = _fig4_matrix(risk_df, source, risk_metric)

        ax = axes[0, col_idx]
        img = ax.imshow(return_matrix.to_numpy(dtype=float), cmap=return_cmap, vmin=-return_abs, vmax=return_abs)
        return_images.append(img)
        _annotate_heatmap(ax, return_matrix, img)
        ax.set_title(FIG4_SOURCE_LABELS[source], fontsize=7, pad=4)

        ax = axes[1, col_idx]
        img = ax.imshow(risk_matrix.to_numpy(dtype=float), cmap=risk_cmap, vmin=risk_min, vmax=risk_max)
        risk_images.append(img)
        _annotate_heatmap(ax, risk_matrix, img)

    for row_idx, row_label in enumerate(["72h return", "24h volatility"]):
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.set_xticks(range(len(FIG4_STATE_LABELS)))
            ax.set_yticks(range(3))
            if row_idx == 1:
                ax.set_xticklabels(FIG4_STATE_LABELS)
            else:
                ax.set_xticklabels([])
            if col_idx == 0:
                ax.set_yticklabels([FIG4_PERIOD_LABELS[p] for p in FIG4_PERIOD_LABELS])
                ax.set_ylabel(row_label, labelpad=8)
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=0, pad=2)
            ax.set_xticks(np.arange(-0.5, len(FIG4_STATE_LABELS), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.0)
            ax.tick_params(which="minor", bottom=False, left=False)
            for spine in ax.spines.values():
                spine.set_visible(False)

    axes[0, 0].text(-0.30, 1.10, "a", transform=axes[0, 0].transAxes, fontsize=8, fontweight="bold")
    axes[1, 0].text(-0.30, 1.10, "b", transform=axes[1, 0].transAxes, fontsize=8, fontweight="bold")

    cbar_return_ax = fig.add_axes([0.925, 0.545, 0.012, 0.335])
    cbar_risk_ax = fig.add_axes([0.925, 0.145, 0.012, 0.335])
    cbar_return = fig.colorbar(return_images[0], cax=cbar_return_ax)
    cbar_risk = fig.colorbar(risk_images[0], cax=cbar_risk_ax)
    cbar_return.set_ticks([-0.02, -0.01, 0.0, 0.01, 0.02])
    cbar_risk.set_ticks([0.004, 0.005, 0.006, 0.007, 0.008])
    cbar_return.ax.set_ylabel("Return (%)", fontsize=6, labelpad=5)
    cbar_risk.ax.set_ylabel("Volatility (%)", fontsize=6, labelpad=5)
    for cbar in (cbar_return, cbar_risk):
        cbar.ax.tick_params(labelsize=5.5, width=0.4, length=2)
        cbar.outline.set_linewidth(0.4)
        ticks = cbar.get_ticks()
        cbar.set_ticklabels([f"{tick * 100:.1f}" for tick in ticks])

    pdf_path = OUTPUT_DIR / "Fig4_publication.pdf"
    png_path = OUTPUT_DIR / "Fig4_publication.png"
    meta_path = OUTPUT_DIR / "Fig4_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig4",
        "title": "BTCUSDT return semantics versus risk semantics",
        "core_judgment": "State ordering is unstable for future returns but more stable for future volatility.",
        "source_files": [
            str(SUMMARY_DIR / "btc_economic_meaning_extended" / "by_period_summary.csv"),
            str(SUMMARY_DIR / "btc_risk_state_semantics_extended" / "by_period_summary.csv"),
        ],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "style_baseline": "Nature / Scientific Reports two-row semantic heatmap.",
        "metrics": {
            "return_row": return_metric,
            "risk_row": risk_metric,
            "return_scale": "Diverging, centered at zero; values annotated as percentage points.",
            "risk_scale": "Sequential, global across selected sources and periods; values annotated as percentages.",
        },
        "sources": FIG4_SOURCE_LABELS,
        "period_labels": FIG4_PERIOD_LABELS,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig4_semantic_ordered_lines() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    return_df, risk_df = _load_fig4_frames()
    return_metric = "future_return_72_mean"
    risk_metric = "future_vol_24_mean"
    periods = [period for period in FIG4_PERIOD_LABELS if period in set(return_df["period"])]
    period_labels = [FIG4_PERIOD_LABELS[p] for p in periods]
    x = np.arange(len(FIG4_STATE_LABELS))

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.25), constrained_layout=False)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.17, wspace=0.24, hspace=0.38)

    period_styles = {
        periods[0]: {"marker": "o", "linestyle": "-", "alpha": 0.95},
        periods[1]: {"marker": "s", "linestyle": "--", "alpha": 0.85},
        periods[2]: {"marker": "^", "linestyle": "-.", "alpha": 0.85},
    }

    for col_idx, source in enumerate(FIG4_SOURCE_ORDER):
        return_matrix = _fig4_matrix(return_df, source, return_metric)
        risk_matrix = _fig4_matrix(risk_df, source, risk_metric)

        ax = axes[0, col_idx]
        for period, label in zip(periods, period_labels):
            values = return_matrix.loc[FIG4_PERIOD_LABELS[period], FIG4_STATE_LABELS].to_numpy(dtype=float) * 100
            style = period_styles[period]
            ax.plot(
                x,
                values,
                color=COLORS["return"],
                linewidth=0.8,
                marker=style["marker"],
                markersize=3.4,
                linestyle=style["linestyle"],
                alpha=style["alpha"],
                label=label if col_idx == 0 else None,
            )
        ax.axhline(0, color=COLORS["axis"], linewidth=0.5, alpha=0.7)
        ax.set_title(FIG4_SOURCE_LABELS[source], fontsize=7, pad=4)

        ax = axes[1, col_idx]
        for period, label in zip(periods, period_labels):
            values = risk_matrix.loc[FIG4_PERIOD_LABELS[period], FIG4_STATE_LABELS].to_numpy(dtype=float) * 100
            style = period_styles[period]
            ax.plot(
                x,
                values,
                color=COLORS["risk"],
                linewidth=0.8,
                marker=style["marker"],
                markersize=3.4,
                linestyle=style["linestyle"],
                alpha=style["alpha"],
                label=label if col_idx == 0 else None,
            )

    for row_idx in range(2):
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.set_xlim(-0.15, 2.15)
            ax.set_xticks(x)
            if row_idx == 1:
                ax.set_xticklabels(FIG4_STATE_LABELS)
            else:
                ax.set_xticklabels([])
            ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
            ax.xaxis.grid(False)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color(COLORS["axis"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(width=0.6, length=2.5, pad=2)

    for ax in axes[0, :]:
        ax.set_ylim(-0.9, 2.2)
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    for ax in axes[1, :]:
        ax.set_ylim(0.25, 0.85)
        ax.set_yticks([0.3, 0.5, 0.7])
    axes[0, 0].set_ylabel("72h return (%)")
    axes[1, 0].set_ylabel("24h volatility (%)")
    for ax in [axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]]:
        ax.set_ylabel("")

    axes[0, 0].text(-0.32, 1.14, "a", transform=axes[0, 0].transAxes, fontsize=8, fontweight="bold")
    axes[1, 0].text(-0.32, 1.14, "b", transform=axes[1, 0].transAxes, fontsize=8, fontweight="bold")

    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        frameon=False,
        handlelength=2.4,
        columnspacing=2.4,
        fontsize=6,
    )

    pdf_path = OUTPUT_DIR / "Fig4_publication_connected.pdf"
    png_path = OUTPUT_DIR / "Fig4_publication_connected.png"
    meta_path = OUTPUT_DIR / "Fig4_publication_connected_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig4",
        "variant": "connected-dot small multiples",
        "core_judgment": "Return-state ordering changes across subperiods, whereas volatility-state ordering stays consistently bear > neutral > bull.",
        "source_files": [
            str(SUMMARY_DIR / "btc_economic_meaning_extended" / "by_period_summary.csv"),
            str(SUMMARY_DIR / "btc_risk_state_semantics_extended" / "by_period_summary.csv"),
        ],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "metrics": {"return_row": return_metric, "risk_row": risk_metric},
        "encoding": {
            "columns": FIG4_SOURCE_LABELS,
            "x_axis": FIG4_STATE_LABELS,
            "line_style": "Test subperiod",
            "top_row": "72h return in percent",
            "bottom_row": "24h volatility in percent",
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def _load_fig5_frame() -> pd.DataFrame:
    path = SUMMARY_DIR / "bootstrap_block_sensitivity.csv"
    frame = pd.read_csv(path)
    rows: list[dict[str, object]] = []
    for model in FIG5_METHOD_ORDER:
        subset = frame[frame["model"].eq(model)].sort_values("bootstrap_block_size")
        if subset.empty:
            continue
        first = subset.iloc[0]
        rows.append(
            {
                "model": model,
                "criterion": "nominal",
                "x": 0,
                "rate": float(first["nominal_sig_risk_rate"]),
                "checks": int(first["nominal_sig_risk_checks"]),
            }
        )
        for idx, (_, row) in enumerate(subset.iterrows(), start=1):
            block_size = int(row["bootstrap_block_size"])
            rows.append(
                {
                    "model": model,
                    "criterion": f"{block_size}h",
                    "x": idx,
                    "rate": float(row["bootstrap_sig_risk_rate"]),
                    "checks": int(row["bootstrap_sig_risk_checks"]),
                }
            )
    return pd.DataFrame(rows)


def make_fig5_bootstrap_slope() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig5_frame()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.16, 3.55),
        gridspec_kw={"width_ratios": [1.04, 1.0]},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.105, right=0.965, top=0.88, bottom=0.19, wspace=0.34)
    ax_a, ax_b = axes

    panel_order = [
        "Main GRU",
        "LogReg + post-proc.",
        "Proxy label",
        "HistGB + post-proc.",
        "TCN-96x4",
    ]
    y_positions = np.arange(len(panel_order))

    nominal = frame[frame["criterion"].eq("nominal")].set_index("model")
    block24 = frame[frame["criterion"].eq("24h")].set_index("model")
    for y, model in zip(y_positions, panel_order):
        if model not in nominal.index or model not in block24.index:
            continue
        style = FIG5_STYLES[model]
        is_focal = model in {"Main GRU", "HistGB + post-proc."}
        line_color = style["color"] if is_focal else "#B8B8B8"
        nominal_rate = float(nominal.loc[model, "rate"])
        block_rate = float(block24.loc[model, "rate"])
        ax_a.plot(
            [nominal_rate, block_rate],
            [y, y],
            color=line_color,
            linewidth=1.2 if is_focal else 0.7,
            solid_capstyle="round",
            zorder=2 if is_focal else 1,
        )
        ax_a.scatter(
            nominal_rate,
            y,
            s=30 if is_focal else 20,
            facecolors="white",
            edgecolors=style["color"] if is_focal else "#AFAFAF",
            linewidths=0.9,
            marker=style["marker"],
            zorder=4,
        )
        ax_a.scatter(
            block_rate,
            y,
            s=30 if is_focal else 20,
            color=style["color"] if is_focal else "#AFAFAF",
            marker=style["marker"],
            zorder=4,
        )
        if is_focal:
            ax_a.text(
                block_rate - 0.018,
                y - 0.25,
                f"$\\Delta$ -{(nominal_rate - block_rate) * 100:.0f} pp",
                fontsize=5.7,
                color=style["color"],
                ha="right",
                va="top",
            )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([FIG5_METHOD_LABELS[m] for m in panel_order])
    for tick, model in zip(ax_a.get_yticklabels(), panel_order):
        if model == "Main GRU":
            tick.set_color(COLORS["main_gru"])
            tick.set_fontweight("bold")
        elif model == "HistGB + post-proc.":
            tick.set_color(COLORS["histgb"])
            tick.set_fontweight("bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 0.82)
    ax_a.set_xticks(np.arange(0.0, 0.81, 0.2))
    ax_a.set_xlabel("Significant risk-layering rate")
    ax_a.set_title("Nominal vs. 24h block", fontsize=6.5, pad=5)
    ax_a.xaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
    ax_a.yaxis.grid(False)
    ax_a.set_axisbelow(True)
    ax_a.scatter([], [], s=26, facecolors="white", edgecolors=COLORS["axis"], linewidths=0.9, label="nominal")
    ax_a.scatter([], [], s=26, color=COLORS["axis"], label="24h block")
    ax_a.legend(loc="lower right", frameon=False, handletextpad=0.5, borderpad=0.2, fontsize=6)

    block_frame = frame[frame["criterion"].ne("nominal")].copy()
    block_frame["block_size"] = block_frame["criterion"].str.replace("h", "", regex=False).astype(int)
    right_label_offsets = {
        "HistGB + post-proc.": 0.020,
        "Main GRU": -0.004,
        "LogReg + post-proc.": 0.020,
        "TCN-96x4": -0.012,
        "Proxy label": -0.018,
    }
    for model in FIG5_METHOD_ORDER:
        subset = block_frame[block_frame["model"].eq(model)].sort_values("block_size")
        if subset.empty:
            continue
        style = FIG5_STYLES[model]
        is_focal = model in {"Main GRU", "HistGB + post-proc."}
        ax_b.plot(
            subset["block_size"],
            subset["rate"],
            color=style["color"] if is_focal else "#B8B8B8",
            linewidth=1.2 if is_focal else 0.7,
            marker=style["marker"],
            markersize=4.4 if is_focal else 3.1,
            linestyle=style["linestyle"] if is_focal else "--",
            zorder=3 if is_focal else 1,
            alpha=1.0 if is_focal else 0.82,
        )
        last = subset.iloc[-1]
        ax_b.text(
            float(last["block_size"]) + 1.8,
            float(last["rate"]) + right_label_offsets.get(model, 0.0),
            FIG5_METHOD_LABELS[model],
            color=style["color"] if is_focal else "#8A8A8A",
            fontsize=6,
            va="center",
            ha="left",
        )

    ax_b.set_xlim(10, 83)
    ax_b.set_ylim(-0.035, 0.36)
    ax_b.set_xticks([12, 24, 48, 72])
    ax_b.set_xticklabels(["12h", "24h", "48h", "72h"])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_b.set_xlabel("Bootstrap block size")
    ax_b.set_ylabel("Rate after bootstrap")
    ax_b.set_title("Block-size sensitivity", fontsize=6.5, pad=5)
    ax_b.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
    ax_b.xaxis.grid(False)
    ax_b.set_axisbelow(True)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color(COLORS["axis"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=0.6, length=2.5, pad=2)

    ax_a.text(-0.18, 1.08, "a", transform=ax_a.transAxes, fontsize=8, fontweight="bold")
    ax_b.text(-0.14, 1.08, "b", transform=ax_b.transAxes, fontsize=8, fontweight="bold")

    pdf_path = OUTPUT_DIR / "Fig5_publication.pdf"
    png_path = OUTPUT_DIR / "Fig5_publication.png"
    meta_path = OUTPUT_DIR / "Fig5_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig5",
        "variant": "two-panel paired contraction and block-size sensitivity",
        "core_judgment": "Nominal significant risk-layering rates contract under block-bootstrap screens, compressing method gaps.",
        "source_files": [str(SUMMARY_DIR / "bootstrap_block_sensitivity.csv")],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "encoding": {
            "panel_a": "Paired dumbbell from nominal to 24h block-bootstrap rate.",
            "panel_b": "Compact block-size sensitivity over 12h, 24h, 48h, and 72h blocks.",
            "focal_methods": ["Main GRU", "HistGB + PP"],
            "secondary_methods": ["Proxy label", "LogReg + PP", "TCN-96x4"],
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig5_bootstrap_dotmatrix() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig5_frame()
    method_order = [
        "Main GRU",
        "LogReg + post-proc.",
        "Proxy label",
        "HistGB + post-proc.",
        "TCN-96x4",
    ]
    criteria = ["nominal", "12h", "24h", "48h", "72h"]
    criterion_labels = ["Nominal", "12h", "24h", "48h", "72h"]
    matrix = frame.pivot(index="model", columns="criterion", values="rate").loc[method_order, criteria]

    cmap = LinearSegmentedColormap.from_list("fig5_rate", ["#F3F3F3", "#C6DBEF", "#6BAED6", "#2166AC"])
    fig, ax = plt.subplots(figsize=(7.16, 2.85), constrained_layout=False)
    fig.subplots_adjust(left=0.17, right=0.89, top=0.82, bottom=0.14)

    x_positions = np.arange(len(criteria))
    y_positions = np.arange(len(method_order))
    for y, model in enumerate(method_order):
        for x, criterion in enumerate(criteria):
            rate = float(matrix.loc[model, criterion])
            color = cmap(rate / 0.8)
            edge = COLORS["axis"]
            lw = 0.35
            if model == "Main GRU" and criterion in {"nominal", "24h"}:
                edge = COLORS["main_gru"]
                lw = 0.9
            elif model == "HistGB + post-proc." and criterion in {"nominal", "24h"}:
                edge = COLORS["histgb"]
                lw = 0.9
            ax.scatter(
                x,
                y,
                s=310,
                color=color,
                edgecolor=edge,
                linewidth=lw,
                zorder=3,
            )
            txt_color = "white" if rate >= 0.45 else COLORS["text"]
            ax.text(
                x,
                y,
                f"{rate * 100:.0f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color=txt_color,
                zorder=4,
            )

    ax.axvline(0.5, color=COLORS["grid"], linewidth=0.8, zorder=0)
    ax.text(0.0, -1.08, "nominal\nscreen", ha="center", va="top", fontsize=6, color=COLORS["text"])
    ax.text(2.5, -1.08, "block-bootstrap screen", ha="center", va="top", fontsize=6, color=COLORS["text"])

    nominal = matrix["nominal"]
    block24 = matrix["24h"]
    delta = (block24 - nominal) * 100
    delta_x = len(criteria) + 0.75
    ax.axvline(len(criteria) - 0.35, color=COLORS["grid"], linewidth=0.8, zorder=0)
    ax.text(delta_x, -1.08, "$\\Delta$ to 24h\n(pp)", ha="center", va="top", fontsize=6, color=COLORS["text"])
    for y, model in enumerate(method_order):
        color = COLORS["main_gru"] if model == "Main GRU" else COLORS["histgb"] if model == "HistGB + post-proc." else "#777777"
        ax.text(
            delta_x,
            y,
            f"{delta.loc[model]:.0f}",
            ha="center",
            va="center",
            fontsize=6.2,
            color=color,
            fontweight="bold" if model in {"Main GRU", "HistGB + post-proc."} else "normal",
        )

    ax.set_xlim(-0.55, delta_x + 0.45)
    ax.set_ylim(len(method_order) - 0.45, -1.28)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(criterion_labels)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([FIG5_METHOD_LABELS[m] for m in method_order])
    for tick, model in zip(ax.get_yticklabels(), method_order):
        if model == "Main GRU":
            tick.set_color(COLORS["main_gru"])
            tick.set_fontweight("bold")
        elif model == "HistGB + post-proc.":
            tick.set_color(COLORS["histgb"])
            tick.set_fontweight("bold")
    ax.tick_params(axis="both", width=0.6, length=2.5, pad=2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    pdf_path = OUTPUT_DIR / "Fig5_publication.pdf"
    png_path = OUTPUT_DIR / "Fig5_publication.png"
    meta_path = OUTPUT_DIR / "Fig5_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig5",
        "variant": "dot-matrix contraction figure",
        "core_judgment": "Nominal significant risk-layering rates contract under block-bootstrap screens, with the 24h contraction shown as a percentage-point effect column.",
        "source_files": [str(SUMMARY_DIR / "bootstrap_block_sensitivity.csv")],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "encoding": {
            "matrix": "Cells report significant risk-layering rates in percent; color intensity encodes the same rate.",
            "delta_column": "24h block-bootstrap rate minus nominal rate, in percentage points.",
            "focal_methods": ["Main GRU", "HistGB + PP"],
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig5_bootstrap_attenuation() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig5_frame()
    method_order = [
        "Main GRU",
        "LogReg + post-proc.",
        "Proxy label",
        "HistGB + post-proc.",
        "TCN-96x4",
    ]
    criteria = ["nominal", "12h", "24h", "48h", "72h"]
    matrix = frame.pivot(index="model", columns="criterion", values="rate").loc[method_order, criteria]
    boot_criteria = ["12h", "24h", "48h", "72h"]

    fig, (ax_main, ax_tiles) = plt.subplots(
        1,
        2,
        figsize=(7.16, 2.65),
        gridspec_kw={"width_ratios": [1.22, 1.0]},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.14, right=0.985, top=0.86, bottom=0.16, wspace=0.18)

    y = np.arange(len(method_order))
    ax_main.set_xlim(-0.02, 0.82)
    ax_main.set_ylim(len(method_order) - 0.5, -0.95)
    ax_main.set_yticks(y)
    ax_main.set_yticklabels([FIG5_METHOD_LABELS[m] for m in method_order])
    ax_main.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_main.set_xlabel("Significant risk-layering rate")
    ax_main.xaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
    ax_main.yaxis.grid(False)
    ax_main.set_axisbelow(True)

    for tick, model in zip(ax_main.get_yticklabels(), method_order):
        if model == "Main GRU":
            tick.set_color(COLORS["main_gru"])
            tick.set_fontweight("bold")
        elif model == "HistGB + post-proc.":
            tick.set_color(COLORS["histgb"])
            tick.set_fontweight("bold")

    ax_main.text(0.0, -0.76, "nominal", ha="left", va="center", fontsize=6, color=COLORS["text"])
    ax_main.text(0.24, -0.76, "24h block", ha="left", va="center", fontsize=6, color=COLORS["text"])
    ax_main.text(0.76, -0.76, "$\\Delta$ pp", ha="right", va="center", fontsize=6, color=COLORS["text"])

    for row_idx, model in enumerate(method_order):
        nominal = float(matrix.loc[model, "nominal"])
        block24 = float(matrix.loc[model, "24h"])
        delta = (block24 - nominal) * 100
        is_focal = model in {"Main GRU", "HistGB + post-proc."}
        color = COLORS["main_gru"] if model == "Main GRU" else COLORS["histgb"] if model == "HistGB + post-proc." else "#B7B7B7"
        line_color = color if is_focal else "#C6C6C6"
        ax_main.plot([block24, nominal], [row_idx, row_idx], color=line_color, linewidth=1.25 if is_focal else 0.75)
        ax_main.scatter(nominal, row_idx, s=22, facecolor="white", edgecolor=color, linewidth=0.85, zorder=3)
        ax_main.scatter(block24, row_idx, s=22, facecolor=color, edgecolor=color, linewidth=0.85, zorder=3)
        ax_main.text(nominal + 0.015, row_idx, f"{nominal * 100:.0f}", ha="left", va="center", fontsize=5.8, color="#666666")
        ax_main.text(block24 - 0.015, row_idx, f"{block24 * 100:.0f}", ha="right", va="center", fontsize=5.8, color=COLORS["text"])
        ax_main.text(
            0.76,
            row_idx,
            f"{delta:.0f}",
            ha="right",
            va="center",
            fontsize=6,
            color=color if is_focal else "#777777",
            fontweight="bold" if is_focal else "normal",
        )

    for spine in ax_main.spines.values():
        spine.set_visible(False)
    ax_main.spines["bottom"].set_visible(True)
    ax_main.spines["bottom"].set_linewidth(0.6)
    ax_main.spines["bottom"].set_color(COLORS["axis"])
    ax_main.tick_params(width=0.6, length=2.5, pad=2)

    cmap = LinearSegmentedColormap.from_list("fig5_tiles", ["#F7F7F7", "#D9EAF7", "#8EC1DF", "#2B7BBA"])
    ax_tiles.set_xlim(-0.5, len(boot_criteria) - 0.5)
    ax_tiles.set_ylim(len(method_order) - 0.5, -0.95)
    ax_tiles.set_xticks(np.arange(len(boot_criteria)))
    ax_tiles.set_xticklabels(boot_criteria)
    ax_tiles.set_yticks([])
    ax_tiles.text(1.5, -0.76, "block-size sensitivity", ha="center", va="center", fontsize=6, color=COLORS["text"])

    for row_idx, model in enumerate(method_order):
        for col_idx, criterion in enumerate(boot_criteria):
            rate = float(matrix.loc[model, criterion])
            rect = Rectangle(
                (col_idx - 0.38, row_idx - 0.30),
                0.76,
                0.60,
                facecolor=cmap(rate / 0.35),
                edgecolor="#FFFFFF",
                linewidth=0.8,
            )
            ax_tiles.add_patch(rect)
            txt_color = "white" if rate >= 0.24 else COLORS["text"]
            ax_tiles.text(col_idx, row_idx, f"{rate * 100:.0f}", ha="center", va="center", fontsize=5.8, color=txt_color)

    for spine in ax_tiles.spines.values():
        spine.set_visible(False)
    ax_tiles.tick_params(width=0.6, length=2.5, pad=2)

    pdf_path = OUTPUT_DIR / "Fig5_publication.pdf"
    png_path = OUTPUT_DIR / "Fig5_publication.png"
    meta_path = OUTPUT_DIR / "Fig5_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig5",
        "variant": "attenuation display with compact block-size tiles",
        "core_judgment": "Nominal significant risk-layering rates contract sharply under the 24h block-bootstrap screen, while longer block sizes keep rates low.",
        "source_files": [str(SUMMARY_DIR / "bootstrap_block_sensitivity.csv")],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "encoding": {
            "left_panel": "Nominal-to-24h attenuation with endpoint values and percentage-point delta.",
            "right_panel": "Small tile strip for 12h, 24h, 48h, and 72h block-bootstrap rates.",
            "focal_methods": ["Main GRU", "HistGB + PP"],
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig5_bootstrap_spec_curve() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = _load_fig5_frame()
    method_order = [
        "Main GRU",
        "HistGB + post-proc.",
        "LogReg + post-proc.",
        "Proxy label",
        "TCN-96x4",
    ]
    criteria = ["nominal", "12h", "24h", "48h", "72h"]
    criterion_labels = ["nominal", "12h", "24h", "48h", "72h"]
    matrix = frame.pivot(index="model", columns="criterion", values="rate").loc[method_order, criteria]
    x = np.arange(len(criteria))

    fig, ax = plt.subplots(figsize=(7.16, 3.15), constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.89, top=0.94, bottom=0.19)

    line_styles = {
        "Main GRU": {"color": COLORS["main_gru"], "linewidth": 1.25, "marker": "o", "zorder": 5, "alpha": 1.0},
        "HistGB + post-proc.": {"color": COLORS["histgb"], "linewidth": 1.25, "marker": "D", "zorder": 5, "alpha": 1.0},
        "LogReg + post-proc.": {"color": "#B0B0B0", "linewidth": 0.50, "marker": "s", "zorder": 2, "alpha": 0.58},
        "Proxy label": {"color": "#C8C8C8", "linewidth": 0.50, "marker": "o", "zorder": 1, "alpha": 0.52},
        "TCN-96x4": {"color": "#BDBDBD", "linewidth": 0.50, "marker": "^", "zorder": 1, "alpha": 0.55},
    }

    for model in reversed(method_order):
        values = matrix.loc[model].to_numpy(dtype=float)
        style = line_styles[model]
        is_focal = model in {"Main GRU", "HistGB + post-proc."}
        ax.plot(
            x,
            values,
            color=style["color"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=4.0 if is_focal else 2.6,
            markerfacecolor=style["color"] if is_focal else "white",
            markeredgecolor=style["color"],
            markeredgewidth=0.75,
            alpha=style["alpha"],
            zorder=style["zorder"],
        )

    ax.axvline(0.5, color=COLORS["grid"], linewidth=0.8, zorder=0)
    label_offsets = {
        "HistGB + post-proc.": 0.008,
        "Main GRU": -0.004,
        "LogReg + post-proc.": 0.033,
        "TCN-96x4": -0.006,
        "Proxy label": 0.032,
    }
    for model in method_order:
        final_value = float(matrix.loc[model, "72h"])
        style = line_styles[model]
        if model not in {"Main GRU", "HistGB + post-proc."}:
            continue
        ax.text(
            4.10,
            final_value + label_offsets.get(model, 0.0),
            FIG5_METHOD_LABELS[model],
            color=style["color"],
            fontsize=6,
            ha="left",
            va="center",
            fontweight="normal",
        )

    ax.set_xlim(-0.12, 4.78)
    ax.set_ylim(-0.06, 0.82)
    ax.set_ylabel("Significant risk-layering rate")
    ax.set_xticks(x)
    ax.set_xticklabels(criterion_labels)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(COLORS["axis"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.5, pad=2)
    ax.set_xlabel("Dependence specification")

    pdf_path = OUTPUT_DIR / "Fig5_publication.pdf"
    png_path = OUTPUT_DIR / "Fig5_publication.png"
    meta_path = OUTPUT_DIR / "Fig5_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "figure": "Fig5",
        "variant": "specification-curve style robustness plot",
        "core_judgment": "Nominal significant risk-layering rates contract under block-bootstrap dependence specifications.",
        "source_files": [str(SUMMARY_DIR / "bootstrap_block_sensitivity.csv")],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
        "encoding": {
            "main_panel": "Significant risk-layering rate across nominal and block-bootstrap specifications.",
            "x_axis": "Nominal independence screen followed by 12h, 24h, 48h, and 72h block-bootstrap settings.",
            "focal_methods": ["Main GRU", "HistGB + PP"],
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig6_drawdown_deconfounding() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature = pd.read_csv(SUMMARY_DIR / "btc_drawdown_deconfounding_comparison.csv")
    feature["model_group"] = np.where(feature["method"].str.contains("GRU"), "Main GRU", "LogReg")
    feature["condition"] = np.where(feature["method"].str.contains("no drawdown"), "Ablated", "Default")
    feature = feature.rename(columns={"macro_f1": "Macro-F1", "risk_layering_rate": "Sig. risk-layering"})
    feature = feature[["model_group", "condition", "Macro-F1", "Sig. risk-layering"]].copy()

    rule = pd.read_csv(SUMMARY_DIR / "tables" / "drawdown_rule_deconfounding.csv")
    rule["model_group"] = rule["Model"].map({"Main GRU": "Main GRU", "Logistic regression": "LogReg"})
    rule["condition"] = np.where(rule["Weak-label rule"].eq("Default"), "Default", "Ablated")
    rule["Macro-F1"] = rule["Macro-F1"].astype(float)
    rule["Sig. risk-layering"] = rule["Sig. risk checks"].map(_parse_sig_rate)
    rule = rule[["model_group", "condition", "Macro-F1", "Sig. risk-layering"]].copy()

    panels = [("a", "Feature removed", feature), ("b", "Rule removed", rule)]
    styles = {
        "Main GRU": {"color": COLORS["main_gru"], "marker": "o", "label": "Main GRU"},
        "LogReg": {"color": COLORS["logreg"], "marker": "s", "label": "LogReg"},
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.35), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.80, bottom=0.25, wspace=0.18)

    for ax, (panel, title, data) in zip(axes, panels):
        for model, style in styles.items():
            sub = data[data["model_group"].eq(model)].set_index("condition")
            start = sub.loc["Default"]
            end = sub.loc["Ablated"]
            ax.annotate(
                "",
                xy=(end["Macro-F1"], end["Sig. risk-layering"]),
                xytext=(start["Macro-F1"], start["Sig. risk-layering"]),
                arrowprops={
                    "arrowstyle": "->",
                    "color": style["color"],
                    "linewidth": 1.05,
                    "shrinkA": 5,
                    "shrinkB": 5,
                    "mutation_scale": 8,
                },
                zorder=3,
            )
            ax.scatter(
                start["Macro-F1"],
                start["Sig. risk-layering"],
                s=38,
                marker=style["marker"],
                facecolor=style["color"],
                edgecolor=style["color"],
                linewidth=0.8,
                zorder=4,
            )
            ax.scatter(
                end["Macro-F1"],
                end["Sig. risk-layering"],
                s=42,
                marker=style["marker"],
                facecolor="white",
                edgecolor=style["color"],
                linewidth=1.0,
                zorder=5,
            )

        if title == "Rule removed":
            labels = {"Main GRU": (8, 2), "LogReg": (8, -4)}
        else:
            labels = {"Main GRU": (8, -12), "LogReg": (-34, 2)}
        for model, (dx, dy) in labels.items():
            end = data[(data["model_group"].eq(model)) & (data["condition"].eq("Ablated"))].iloc[0]
            ax.annotate(
                styles[model]["label"],
                xy=(end["Macro-F1"], end["Sig. risk-layering"]),
                xytext=(dx, dy),
                textcoords="offset points",
                color=styles[model]["color"],
                fontsize=6,
                ha="left" if dx >= 0 else "right",
                va="center",
                clip_on=False,
            )

        ax.text(-0.078, 1.24, panel, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlabel("Proxy-label Macro-F1")
        ax.set_xlim(0.58, 0.91)
        ax.set_ylim(0.05, 0.82)
        ax.set_yticks(np.arange(0.1, 0.81, 0.2))
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        ax.tick_params(width=0.6, length=2.5, pad=2)
    axes[0].set_ylabel("Significant risk-layering rate")
    axes[1].tick_params(labelleft=False)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["axis"], markeredgecolor=COLORS["axis"], markersize=4.6, label="Default"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["axis"], markersize=4.6, label="Ablated"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.055), columnspacing=2.4)

    pdf_path = OUTPUT_DIR / "Fig6_publication.pdf"
    png_path = OUTPUT_DIR / "Fig6_publication.png"
    meta_path = OUTPUT_DIR / "Fig6_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    metadata = {
        "figure": "Fig6",
        "variant": "two-panel before-after arrow plot",
        "core_judgment": "Removing the drawdown anchor weakens risk semantics even when proxy-label fit can improve.",
        "source_files": [
            str(SUMMARY_DIR / "btc_drawdown_deconfounding_comparison.csv"),
            str(SUMMARY_DIR / "tables" / "drawdown_rule_deconfounding.csv"),
        ],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig7_sor_diagnostic() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(SUMMARY_DIR / "sor_downstream_relationship.csv")
    panels = [("a", "Proxy label", "Proxy labels"), ("b", "LogReg + post-proc.", "LogReg + PP")]
    variant_markers = {"default": "o", "loose": "^", "strict": "s"}
    asset_colors = {
        "XRP": "#CC3311",
        "BTC": "#6F8798",
        "ETH": "#6F8798",
        "BNB": "#6F8798",
        "SOL": "#6F8798",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.45), sharex=True, sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.25, wspace=0.14)

    for ax, (panel, model, title) in zip(axes, panels):
        data = frame[frame["model"].eq(model)].copy()
        for _, row in data.iterrows():
            is_xrp = row["asset"] == "XRP"
            ax.scatter(
                row["sor"],
                row["sig_risk_rate"],
                s=44 if is_xrp else 30,
                marker=variant_markers[row["label_variant"]],
                facecolor=asset_colors[row["asset"]] if is_xrp else "white",
                edgecolor=asset_colors[row["asset"]] if is_xrp else "#6F8798",
                linewidth=0.9,
                alpha=1.0 if is_xrp else 0.78,
                zorder=4 if is_xrp else 2,
            )
        xrp = data[data["asset"].eq("XRP")]
        if not xrp.empty:
            x_mid = float(xrp["sor"].mean())
            y_mid = float(xrp["sig_risk_rate"].mean())
            ax.text(x_mid - 0.08, y_mid - 0.08, "XRP", color="#CC3311", fontsize=6, ha="right", va="center")

        ax.text(-0.078, 1.24, panel, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlabel("Semantic Orientation Ratio")
        ax.set_xlim(0.9, 6.55)
        ax.set_ylim(0.0, 0.9)
        ax.set_yticks(np.arange(0.0, 0.91, 0.2))
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        ax.tick_params(width=0.6, length=2.5, pad=2)
    axes[0].set_ylabel("Significant risk-layering rate")
    axes[1].tick_params(labelleft=False)

    variant_handles = [
        plt.Line2D([0], [0], marker=variant_markers[v], color="none", markerfacecolor="white", markeredgecolor="#6F8798", markersize=4.5, label=v)
        for v in ["default", "loose", "strict"]
    ]
    asset_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#CC3311", markeredgecolor="#CC3311", markersize=4.8, label="XRP"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#6F8798", markersize=4.8, label="Other assets"),
    ]
    fig.legend(handles=asset_handles + variant_handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.065), columnspacing=1.6)

    pdf_path = OUTPUT_DIR / "Fig7_publication.pdf"
    png_path = OUTPUT_DIR / "Fig7_publication.png"
    meta_path = OUTPUT_DIR / "Fig7_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    metadata = {
        "figure": "Fig7",
        "variant": "two-panel anomaly scatter",
        "core_judgment": "SOR separates XRP as a proxy-label misalignment anomaly rather than serving as a continuous quality predictor.",
        "source_files": [str(SUMMARY_DIR / "sor_downstream_relationship.csv")],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def make_fig8_tail_risk_concentration() -> dict[str, str]:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for asset in ["btc", "eth"]:
        path = SUMMARY_DIR / "selective_tail_risk_validation" / asset / f"tail_risk_concentration_metrics_{asset}.csv"
        data = pd.read_csv(path)
        data["asset"] = asset.upper()
        frames.append(data)
    frame = pd.concat(frames, ignore_index=True)

    method_order = ["Proxy Label", "LogReg + post-processing", "HistGB + post-processing", "Main GRU"]
    method_styles = {
        "Main GRU": {"color": COLORS["main_gru"], "linewidth": 1.25, "marker": "o", "alpha": 1.0, "zorder": 5},
        "HistGB + post-processing": {"color": COLORS["histgb"], "linewidth": 1.25, "marker": "D", "alpha": 1.0, "zorder": 5},
        "LogReg + post-processing": {"color": "#8C8C8C", "linewidth": 0.65, "marker": "s", "alpha": 0.80, "zorder": 2},
        "Proxy Label": {"color": "#BDBDBD", "linewidth": 0.65, "marker": "o", "alpha": 0.75, "zorder": 1},
    }
    panel_specs = [
        ("a", "BTC, 2% downside", "BTC", "Precision2pct"),
        ("b", "ETH, 2% downside", "ETH", "Precision2pct"),
        ("c", "BTC, 5% downside", "BTC", "Precision5pct"),
        ("d", "ETH, 5% downside", "ETH", "Precision5pct"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.0), sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.17, wspace=0.16, hspace=0.39)

    for ax, (panel, title, asset, metric) in zip(axes.ravel(), panel_specs):
        data = frame[frame["asset"].eq(asset)].copy()
        for method in method_order:
            sub = data[data["Method"].eq(method)].sort_values("Budget")
            style = method_styles[method]
            is_focal = method in {"Main GRU", "HistGB + post-processing"}
            ax.plot(
                sub["Budget"].to_numpy(dtype=float) * 100,
                sub[metric].to_numpy(dtype=float),
                color=style["color"],
                linewidth=style["linewidth"],
                marker=style["marker"],
                markersize=3.8 if is_focal else 2.7,
                markerfacecolor=style["color"] if is_focal else "white",
                markeredgecolor=style["color"],
                markeredgewidth=0.75,
                alpha=style["alpha"],
                zorder=style["zorder"],
            )
        ax.text(-0.078, 1.20, panel, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
        ax.set_title(title, loc="left", pad=14)
        ax.set_xlim(1.5, 15.5)
        ax.set_xticks([2, 5, 10, 15])
        ax.set_ylim(0.0, 0.76 if metric == "Precision2pct" else 0.46)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.3)
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        ax.tick_params(width=0.6, length=2.5, pad=2)
    axes[0, 0].set_ylabel("Precision")
    axes[1, 0].set_ylabel("Precision")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    axes[1, 0].set_xlabel("Alert budget (%)")
    axes[1, 1].set_xlabel("Alert budget (%)")

    handles = [
        plt.Line2D(
            [0],
            [0],
            color=method_styles[m]["color"],
            linewidth=method_styles[m]["linewidth"],
            marker=method_styles[m]["marker"],
            markerfacecolor=method_styles[m]["color"] if m in {"Main GRU", "HistGB + post-processing"} else "white",
            markeredgecolor=method_styles[m]["color"],
            markersize=4,
            label=m.replace(" + post-processing", " + PP"),
        )
        for m in method_order
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045), columnspacing=1.7)

    pdf_path = OUTPUT_DIR / "Fig8_publication.pdf"
    png_path = OUTPUT_DIR / "Fig8_publication.png"
    meta_path = OUTPUT_DIR / "Fig8_publication_meta.json"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    metadata = {
        "figure": "Fig8",
        "variant": "integrated four-panel alert-budget precision curve",
        "core_judgment": "Under limited alert budgets, Main GRU has stronger broad-tail risk concentration, especially on ETHUSDT.",
        "source_files": [
            str(SUMMARY_DIR / "selective_tail_risk_validation" / "btc" / "tail_risk_concentration_metrics_btc.csv"),
            str(SUMMARY_DIR / "selective_tail_risk_validation" / "eth" / "tail_risk_concentration_metrics_eth.csv"),
        ],
        "outputs": {"pdf": str(pdf_path), "png": str(png_path)},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_path), "png": str(png_path), "meta": str(meta_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build APIN publication-ready figure candidates.")
    parser.add_argument(
        "--figure",
        choices=["fig2", "fig3", "fig4", "fig4_connected", "fig5", "fig6", "fig7", "fig8", "all"],
        default="fig2",
        help="Figure candidate to generate.",
    )
    args = parser.parse_args()

    if args.figure in {"fig2", "all"}:
        outputs = make_fig2_temporal_backbones()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig3", "all"}:
        outputs = make_fig3_ranking_reversal()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig4", "all"}:
        outputs = make_fig4_semantic_panels()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig4_connected", "all"}:
        outputs = make_fig4_semantic_ordered_lines()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig5", "all"}:
        outputs = make_fig5_bootstrap_spec_curve()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig6", "all"}:
        outputs = make_fig6_drawdown_deconfounding()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig7", "all"}:
        outputs = make_fig7_sor_diagnostic()
        print(json.dumps(outputs, indent=2))
    if args.figure in {"fig8", "all"}:
        outputs = make_fig8_tail_risk_concentration()
        print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
