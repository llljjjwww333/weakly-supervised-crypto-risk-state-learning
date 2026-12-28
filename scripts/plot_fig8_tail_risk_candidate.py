from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary" / "selective_tail_risk_validation"
OUT_DIR = ROOT / "figures" / "candidates"

METHOD_STYLE = {
    "Proxy Label": {
        "label": "Proxy label",
        "color": "#B7B7B7",
        "marker": "o",
        "linestyle": ":",
        "filled": False,
    },
    "LogReg + post-processing": {
        "label": "LogReg + PP",
        "color": "#707070",
        "marker": "s",
        "linestyle": "--",
        "filled": False,
    },
    "HistGB + post-processing": {
        "label": "HistGB + PP",
        "color": "#D55E00",
        "marker": "D",
        "linestyle": "-",
        "filled": True,
    },
    "Main GRU": {
        "label": "Main GRU",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
        "filled": True,
    },
}


def set_style() -> None:
    apply_apin_figure_style(
        label_size=7.0,
        tick_size=6.4,
        title_size=7.2,
        legend_size=6.1,
        axis_width=0.6,
    )


def load_data(asset: str) -> pd.DataFrame:
    path = (
        SUMMARY
        / asset.lower()
        / f"tail_risk_concentration_metrics_{asset.lower()}.csv"
    )
    return pd.read_csv(path)


def draw_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric: str,
    panel_label: str,
    title: str | None,
) -> None:
    for method in METHOD_STYLE:
        style = METHOD_STYLE[method]
        sub = data.loc[data["Method"].eq(method)].sort_values("Budget")
        color = style["color"]
        ax.plot(
            sub["Budget"] * 100,
            sub[metric],
            color=color,
            linewidth=1.25 if style["filled"] else 1.05,
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.0,
            markerfacecolor=color if style["filled"] else "white",
            markeredgecolor=color,
            markeredgewidth=0.8,
            zorder=4 if method == "Main GRU" else 3,
        )

    if title:
        ax.set_title(title, pad=5)
    ax.text(
        -0.10,
        1.05,
        panel_label,
        transform=ax.transAxes,
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.set_xlim(1.5, 15.5)
    ax.set_xticks([2, 5, 10, 15])
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.38, alpha=0.68)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    btc = load_data("btc")
    eth = load_data("eth")

    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.05), sharex=True)
    fig.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.20,
        top=0.91,
        wspace=0.12,
        hspace=0.25,
    )

    draw_panel(axes[0, 0], btc, "Precision2pct", "a", "BTCUSDT")
    draw_panel(axes[0, 1], eth, "Precision2pct", "b", "ETHUSDT")
    draw_panel(axes[1, 0], btc, "Precision5pct", "c", None)
    draw_panel(axes[1, 1], eth, "Precision5pct", "d", None)

    for ax in axes[0]:
        ax.set_ylim(0.28, 0.75)
        ax.set_yticks([0.30, 0.40, 0.50, 0.60, 0.70])
        ax.tick_params(labelbottom=False)
    for ax in axes[1]:
        ax.set_ylim(0.00, 0.43)
        ax.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40])

    for ax in axes.flat:
        ax.yaxis.set_major_formatter(
            mpl.ticker.PercentFormatter(xmax=1.0, decimals=0)
        )

    axes[0, 0].set_ylabel("2% downside precision")
    axes[1, 0].set_ylabel("5% downside precision")
    axes[0, 1].tick_params(labelleft=False)
    axes[1, 1].tick_params(labelleft=False)
    fig.supxlabel("Alert budget (%)", x=0.55, y=0.105, fontsize=7.0)

    handles = []
    for method, style in METHOD_STYLE.items():
        handles.append(
            mpl.lines.Line2D(
                [0],
                [0],
                color=style["color"],
                linewidth=1.2 if style["filled"] else 1.0,
                linestyle=style["linestyle"],
                marker=style["marker"],
                markerfacecolor=style["color"] if style["filled"] else "white",
                markeredgecolor=style["color"],
                markeredgewidth=0.8,
                markersize=4.2,
                label=style["label"],
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.025),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )

    out_pdf = OUT_DIR / "fig8_tail_risk_budget_sci_candidate.pdf"
    out_png = OUT_DIR / "fig8_tail_risk_budget_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
