from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary"
FRAMEWORK_DIR = SUMMARY / "evaluation_framework_increment"
OUT_DIR = ROOT / "figures" / "candidates"

MODEL_ORDER = [
    "Logreg + post-proc.",
    "HistGB + post-proc.",
    "GRU",
    "TCN-96x4",
    "Transformer-2L",
]

MODEL_LABELS = {
    "Logreg + post-proc.": "LogReg + PP",
    "HistGB + post-proc.": "HistGB + PP",
    "GRU": "Main GRU",
    "TCN-96x4": "TCN-96x4",
    "Transformer-2L": "Transformer-2L",
}

MODEL_COLORS = {
    "Logreg + post-proc.": "#3F3F3F",
    "HistGB + post-proc.": "#D55E00",
    "GRU": "#0072B2",
    "TCN-96x4": "#858585",
    "Transformer-2L": "#B8B8B8",
}

METRICS = [
    ("macro_f1", "Macro-F1\nhigher", True),
    ("daily_switch_rate", "Switch/day\nlower", False),
    ("risk_order_rate", "Risk order\nhigher", True),
    ("significant_risk_layering_rate", "Nominal risk\nhigher", True),
    ("bootstrap_sig_risk_rate", "Bootstrap risk\nhigher", True),
]

FRAMEWORKS = [
    ("classification_only", "C only"),
    ("ct_weighted_mcdm", "C + T weighted"),
    ("ct_topsis_mcdm", "C + T TOPSIS"),
    ("cts_weighted_oracle", "C + T + S"),
    ("semantic_protocol", "Semantic protocol"),
]

METHOD_ORDER = ["logreg", "logreg_postproc", "histgb_postproc", "main_gru"]
METHOD_LABELS = {
    "logreg": "LogReg",
    "logreg_postproc": "LogReg + PP",
    "histgb_postproc": "HistGB + PP",
    "main_gru": "Main GRU",
}
METHOD_SHORT = {
    "logreg": "LR",
    "logreg_postproc": "LR+PP",
    "histgb_postproc": "HGB+PP",
    "main_gru": "GRU",
}
METHOD_COLORS = {
    "logreg": "#A9A9A9",
    "logreg_postproc": "#3F3F3F",
    "histgb_postproc": "#D55E00",
    "main_gru": "#0072B2",
}

POOL_ORDER = ["cross_asset_common", "btc_extended"]
POOL_LABELS = {
    "cross_asset_common": "Five-asset common",
    "btc_extended": "BTC extended",
}


def set_style() -> None:
    apply_apin_figure_style(
        label_size=7.0,
        tick_size=6.2,
        title_size=7.2,
        legend_size=5.8,
        axis_width=0.55,
    )


def load_rank_data() -> pd.DataFrame:
    base = pd.read_csv(SUMMARY / "btc_extended_candidate_tradeoff.csv")
    base = base[base["model"].isin(MODEL_ORDER)].copy()
    boot = pd.read_csv(SUMMARY / "bootstrap_block_sensitivity.csv")
    boot = boot.loc[
        boot["bootstrap_block_size"].eq(24),
        ["model", "bootstrap_sig_risk_rate"],
    ].copy()
    boot["model"] = boot["model"].replace(
        {"Main GRU": "GRU", "LogReg + post-proc.": "Logreg + post-proc."}
    )
    data = base.merge(boot, on="model", how="left")
    data["model"] = pd.Categorical(data["model"], MODEL_ORDER, ordered=True)
    return data.sort_values("model").reset_index(drop=True)


def load_framework_data() -> pd.DataFrame:
    return pd.read_csv(FRAMEWORK_DIR / "framework_selection_comparison.csv")


def normalized_benefit(values: pd.Series, higher_is_better: bool) -> pd.Series:
    observed = values.dropna()
    if observed.empty or np.isclose(observed.max(), observed.min()):
        return pd.Series(0.5, index=values.index)
    score = (values - observed.min()) / (observed.max() - observed.min())
    return score if higher_is_better else 1.0 - score


def panel_label(ax: plt.Axes, label: str, x: float = -0.03, y: float = 1.10) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def draw_rank_matrix(ax: plt.Axes, data: pd.DataFrame) -> None:
    y_positions = np.arange(len(MODEL_ORDER))[::-1]

    for col, (metric, _, higher_is_better) in enumerate(METRICS):
        values = data[metric]
        ranks = values.rank(
            method="min",
            ascending=not higher_is_better,
            na_option="bottom",
        )
        benefit = normalized_benefit(values, higher_is_better)

        for row, model in enumerate(MODEL_ORDER):
            y = y_positions[row]
            value = values.iloc[row]
            if pd.isna(value):
                ax.scatter(
                    col,
                    y,
                    s=160,
                    marker="s",
                    facecolor="white",
                    edgecolor="#BDBDBD",
                    linewidth=0.7,
                    zorder=2,
                )
                ax.text(
                    col,
                    y,
                    "--",
                    ha="center",
                    va="center",
                    fontsize=6.0,
                    color="#777777",
                    zorder=3,
                )
                continue

            size = 110 + 185 * float(benefit.iloc[row])
            ax.scatter(
                col,
                y,
                s=size,
                marker="o",
                facecolor=MODEL_COLORS[model],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            ax.text(
                col,
                y,
                str(int(ranks.iloc[row])),
                ha="center",
                va="center",
                fontsize=6.0,
                color="white",
                fontweight="bold",
                zorder=4,
            )

    ax.set_xlim(-0.55, len(METRICS) - 0.45)
    ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels([label for _, label, _ in METRICS], ha="center")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([MODEL_LABELS[model] for model in MODEL_ORDER])
    ax.tick_params(axis="both", length=0, pad=4)

    for y in np.arange(-0.5, len(MODEL_ORDER), 1):
        ax.axhline(y, color="#E5E5E5", linewidth=0.45, zorder=0)
    for x in np.arange(-0.5, len(METRICS), 1):
        ax.axvline(x, color="#E5E5E5", linewidth=0.45, zorder=0)

    for label, model in zip(ax.get_yticklabels(), MODEL_ORDER):
        label.set_color(MODEL_COLORS[model])
        if model in {"Logreg + post-proc.", "HistGB + post-proc.", "GRU"}:
            label.set_fontweight("bold")

    ax.set_title("Cross-criterion rank reversal", fontweight="bold", pad=27)
    ax.text(
        0.5,
        1.035,
        "Number = rank; circle area = normalized within-criterion benefit",
        transform=ax.transAxes,
        fontsize=5.5,
        color="#555555",
        ha="center",
        va="bottom",
    )
    panel_label(ax, "a", x=-0.02, y=1.105)
    for spine in ax.spines.values():
        spine.set_visible(False)


def selection_shares(
    data: pd.DataFrame,
    pool: str,
    framework: str,
) -> tuple[dict[str, float], int]:
    subset = data[(data["pool"] == pool) & (data["framework"] == framework)]
    counts = subset["selected_method"].value_counts()
    total = len(subset)
    shares = {method: float(counts.get(method, 0)) / total for method in METHOD_ORDER}
    return shares, total


def draw_selection_composition(ax: plt.Axes, data: pd.DataFrame) -> None:
    y_positions = np.arange(len(FRAMEWORKS))[::-1]
    centers = [0.25, 0.75]
    bar_width = 0.40

    for row, (framework, _) in enumerate(FRAMEWORKS):
        y = y_positions[row]
        for pool, center in zip(POOL_ORDER, centers):
            shares, total = selection_shares(data, pool, framework)
            left = center - bar_width / 2
            for method in METHOD_ORDER:
                width = bar_width * shares[method]
                if width <= 0:
                    continue
                ax.barh(
                    y,
                    width,
                    left=left,
                    height=0.58,
                    color=METHOD_COLORS[method],
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=2,
                )
                if shares[method] >= 0.19:
                    count = int(round(shares[method] * total))
                    text = str(count) if total > 1 else METHOD_SHORT[method]
                    ax.text(
                        left + width / 2,
                        y,
                        text,
                        ha="center",
                        va="center",
                        fontsize=5.3,
                        fontweight="bold",
                        color="white",
                        zorder=3,
                    )
                left += width

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.55, len(FRAMEWORKS) - 0.45)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([label for _, label in FRAMEWORKS])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([])
    for center, pool in zip(centers, POOL_ORDER):
        ax.text(
            center,
            1.025,
            POOL_LABELS[pool],
            transform=ax.get_xaxis_transform(),
            fontsize=6.1,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
    ax.text(
        0.5,
        1.245,
        "Selected-model composition",
        transform=ax.transAxes,
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="bottom",
    )
    ax.text(
        0.5,
        1.175,
        "Common pool: count of 5 assets; BTC pool: selected model",
        transform=ax.transAxes,
        fontsize=5.4,
        color="#555555",
        ha="center",
        va="bottom",
    )
    panel_label(ax, "b", x=-0.03, y=1.245)

    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="none",
            markersize=5.2,
            label=METHOD_LABELS[method],
        )
        for method in METHOD_ORDER
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=4,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.55,
        borderaxespad=0.0,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)


def mean_regret(
    data: pd.DataFrame,
    pool: str,
    framework: str,
) -> float:
    subset = data[(data["pool"] == pool) & (data["framework"] == framework)]
    return float(subset["semantic_regret_vs_protocol"].mean())


def draw_regret_dotplot(ax: plt.Axes, data: pd.DataFrame) -> None:
    y_positions = np.arange(len(FRAMEWORKS))[::-1]
    pool_styles = {
        "cross_asset_common": {
            "color": "#5B5B5B",
            "marker": "o",
            "label": "Five-asset common",
        },
        "btc_extended": {
            "color": "#D55E00",
            "marker": "D",
            "label": "BTC extended",
        },
    }

    for y, (framework, _) in zip(y_positions, FRAMEWORKS):
        common = mean_regret(data, "cross_asset_common", framework)
        btc = mean_regret(data, "btc_extended", framework)
        ax.plot(
            [common, btc],
            [y, y],
            color="#D2D2D2",
            linewidth=0.9,
            zorder=1,
        )
        for pool, value in [
            ("cross_asset_common", common),
            ("btc_extended", btc),
        ]:
            style = pool_styles[pool]
            ax.scatter(
                value,
                y,
                s=28,
                marker=style["marker"],
                facecolor=style["color"],
                edgecolor="white",
                linewidth=0.55,
                zorder=3,
            )
            if value > 0:
                ax.annotate(
                    f"{value:.3f}",
                    (value, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    fontsize=4.9,
                    color=style["color"],
                    ha="left",
                    va="center",
                )

    ax.axvline(0, color="#777777", linewidth=0.55, zorder=0)
    ax.set_xlim(-0.012, 0.335)
    ax.set_ylim(-0.55, len(FRAMEWORKS) - 0.45)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([label for _, label in FRAMEWORKS])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Mean semantic regret", labelpad=3)
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.text(
        0.5,
        1.145,
        "Cost of selection disagreement",
        transform=ax.transAxes,
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="bottom",
    )
    panel_label(ax, "c", x=-0.03, y=1.145)

    handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            linestyle="none",
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=5.0,
            label=style["label"],
        )
        for style in pool_styles.values()
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.025),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rank_data = load_rank_data()
    framework_data = load_framework_data()

    fig = plt.figure(figsize=(7.08, 4.45))
    outer = fig.add_gridspec(
        1,
        2,
        left=0.125,
        right=0.985,
        bottom=0.13,
        top=0.84,
        width_ratios=[1.22, 1.10],
        wspace=0.34,
    )
    ax_rank = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(
        2,
        1,
        height_ratios=[1.0, 0.90],
        hspace=0.34,
    )
    ax_selection = fig.add_subplot(right[0, 0])
    ax_regret = fig.add_subplot(right[1, 0])

    draw_rank_matrix(ax_rank, rank_data)
    draw_selection_composition(ax_selection, framework_data)
    draw_regret_dotplot(ax_regret, framework_data)

    out_pdf = OUT_DIR / "fig3_ranking_reversal_sci_candidate.pdf"
    out_png = OUT_DIR / "fig3_ranking_reversal_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
