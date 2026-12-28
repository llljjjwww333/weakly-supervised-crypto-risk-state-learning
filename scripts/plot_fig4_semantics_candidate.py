from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary"
OUT_DIR = ROOT / "figures" / "candidates"

SOURCE_ORDER = ["proxy_label", "logreg_postproc", "main_gru"]
SOURCE_LABELS = {
    "proxy_label": "Proxy labels",
    "logreg_postproc": "LogReg + PP",
    "main_gru": "Main GRU",
}
STATE_ORDER = ["bear", "neutral", "bull"]
STATE_LABELS = ["Bear", "Neutral", "Bull"]
PERIOD_ORDER = ["2025-H1", "2025-H2", "2026-H1"]
PERIOD_LABELS = {
    "2025-H1": "2025-H1",
    "2025-H2": "2025-H2",
    "2026-H1": "2026-YTD",
}
PERIOD_STYLES = {
    "2025-H1": {
        "marker": "o",
        "linestyle": "-",
        "filled": True,
        "alpha": 0.98,
    },
    "2025-H2": {
        "marker": "s",
        "linestyle": "--",
        "filled": False,
        "alpha": 0.78,
    },
    "2026-H1": {
        "marker": "^",
        "linestyle": "-.",
        "filled": False,
        "alpha": 0.88,
    },
}
RETURN_COLOR = "#555555"
RISK_COLOR = "#0072B2"


def set_style() -> None:
    apply_apin_figure_style(label_size=6.8, tick_size=6.1, title_size=7.0, legend_size=6.0, axis_width=0.5)


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.loc[frame["source"].isin(SOURCE_ORDER)].copy()
    frame["source"] = pd.Categorical(frame["source"], SOURCE_ORDER, ordered=True)
    frame["state_label"] = pd.Categorical(frame["state_label"], STATE_ORDER, ordered=True)
    frame["period"] = pd.Categorical(frame["period"], PERIOD_ORDER, ordered=True)
    return frame


def draw_profiles(
    ax: plt.Axes,
    frame: pd.DataFrame,
    source: str,
    metric: str,
    color: str,
    show_legend: bool,
) -> None:
    x = np.arange(len(STATE_ORDER))
    subset = frame.loc[frame["source"].eq(source)]
    matrix = subset.pivot(index="period", columns="state_label", values=metric).reindex(
        index=PERIOD_ORDER,
        columns=STATE_ORDER,
    )
    for period in PERIOD_ORDER:
        values = matrix.loc[period].to_numpy(dtype=float) * 100
        style = PERIOD_STYLES[period]
        marker_face = color if style["filled"] else "white"
        ax.plot(
            x,
            values,
            color=color,
            linewidth=0.85,
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=3.8,
            markerfacecolor=marker_face,
            markeredgecolor=color,
            markeredgewidth=0.65,
            alpha=style["alpha"],
            label=PERIOD_LABELS[period] if show_legend else None,
            zorder=3,
        )

    ax.set_xlim(-0.16, len(STATE_ORDER) - 0.84)
    ax.set_xticks(x)
    ax.set_xticklabels(STATE_LABELS)
    ax.grid(True, axis="y", color="#D8D8D8", linewidth=0.38, alpha=0.72)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return_df = prepare(pd.read_csv(SUMMARY / "btc_economic_meaning_extended" / "by_period_summary.csv"))
    risk_df = prepare(pd.read_csv(SUMMARY / "btc_risk_state_semantics_extended" / "by_period_summary.csv"))

    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.55), sharey="row")
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.205, top=0.900, wspace=0.235, hspace=0.355)

    for col, source in enumerate(SOURCE_ORDER):
        draw_profiles(
            axes[0, col],
            return_df,
            source,
            "future_return_72_mean",
            RETURN_COLOR,
            show_legend=col == 0,
        )
        draw_profiles(
            axes[1, col],
            risk_df,
            source,
            "future_vol_24_mean",
            RISK_COLOR,
            show_legend=False,
        )
        axes[0, col].set_title(SOURCE_LABELS[source], pad=5)
        axes[0, col].set_xticklabels([])

    for ax in axes[0, :]:
        ax.axhline(0, color="#303030", linewidth=0.55, alpha=0.72, zorder=1)
        ax.set_ylim(-0.8, 2.1)
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    for ax in axes[1, :]:
        ax.set_ylim(0.28, 0.82)
        ax.set_yticks([0.3, 0.5, 0.7])

    axes[0, 0].set_ylabel("72h mean return (%)")
    axes[1, 0].set_ylabel("24h volatility (%)")
    axes[0, 0].text(
        -0.20,
        1.12,
        "(a)",
        transform=axes[0, 0].transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    axes[1, 0].text(
        -0.20,
        1.12,
        "(b)",
        transform=axes[1, 0].transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=3,
        frameon=False,
        handlelength=2.35,
        columnspacing=2.0,
        handletextpad=0.45,
    )

    out_pdf = OUT_DIR / "fig4_semantic_panels_sci_candidate.pdf"
    out_png = OUT_DIR / "fig4_semantic_panels_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
