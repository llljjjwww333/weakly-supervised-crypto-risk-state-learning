from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "experiments" / "summary" / "remote_3090_btc_backbone_model_family_summary.csv"
OUT_DIR = ROOT / "figures" / "candidates"

ORDER = [
    "gru_1l",
    "tcn96_4l",
    "transformer_2l",
    "patchtst_2l",
    "patchtst_2l_invfreq",
    "patchtst_3l_128",
]

MODEL_LABELS = {
    "gru_1l": "GRU-1L",
    "tcn96_4l": "TCN-96x4",
    "transformer_2l": "Transformer-2L",
    "patchtst_2l": "PatchTST-2L",
    "patchtst_2l_invfreq": "PatchTST-w",
    "patchtst_3l_128": "PatchTST-3L-128",
}

MODEL_STYLES = {
    "gru_1l": {
        "color": "#0072B2",
        "marker": "D",
        "filled": True,
    },
    "tcn96_4l": {
        "color": "#D55E00",
        "marker": "^",
        "filled": True,
    },
    "transformer_2l": {
        "color": "#858585",
        "marker": "o",
        "filled": False,
    },
    "patchtst_2l": {
        "color": "#858585",
        "marker": "s",
        "filled": False,
    },
    "patchtst_2l_invfreq": {
        "color": "#858585",
        "marker": "X",
        "filled": False,
    },
    "patchtst_3l_128": {
        "color": "#858585",
        "marker": "P",
        "filled": False,
    },
}

PANELS = [
    ("macro_f1_mean", "macro_f1_std", r"Macro-F1 $\uparrow$", (0.50, 0.71), None),
    (
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        r"Balanced accuracy $\uparrow$",
        (0.49, 0.74),
        None,
    ),
    ("daily_switch_rate_mean", "daily_switch_rate_std", r"Switches/day $\downarrow$", (0.45, 1.05), None),
    (
        "significant_risk_layering_rate_mean",
        "significant_risk_layering_rate_std",
        r"Significant risk layering $\uparrow$",
        (0.15, 0.75),
        "percent",
    ),
]


def set_style() -> None:
    apply_apin_figure_style(label_size=7.0, tick_size=6.3, title_size=7.0, legend_size=6.0, axis_width=0.58)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT)
    df = df[df["family"].isin(ORDER)].copy()
    df["family"] = pd.Categorical(df["family"], ORDER, ordered=True)
    df = df.sort_values("family").reset_index(drop=True)
    df["label"] = df["family"].map(MODEL_LABELS)
    return df


def draw_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    error_col: str,
    xlabel: str,
    xlim: tuple[float, float],
    formatter: str | None,
    y: np.ndarray,
    panel_label: str,
) -> None:
    for i, row in df.iterrows():
        family = str(row["family"])
        style = MODEL_STYLES[family]
        color = style["color"]
        marker_face = color if style["filled"] else "white"
        ax.errorbar(
            row[value_col],
            y[i],
            xerr=row[error_col],
            fmt=style["marker"],
            markersize=4.8 if style["filled"] else 4.35,
            color=color,
            markerfacecolor=marker_face,
            markeredgecolor=color,
            markeredgewidth=0.70,
            ecolor=color,
            elinewidth=0.68,
            capsize=1.6,
            alpha=1.0 if style["filled"] else 0.82,
            zorder=3 if style["filled"] else 2,
        )
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.55, len(df) - 0.45)
    ax.grid(True, axis="x", color="#D8D8D8", linewidth=0.38, alpha=0.72)
    ax.grid(False, axis="y")
    ax.text(
        -0.10,
        1.035,
        panel_label,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    if formatter == "percent":
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    y = np.arange(len(df))[::-1]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.45, 4.05),
        sharey=True,
        gridspec_kw={
            "left": 0.185,
            "right": 0.985,
            "bottom": 0.105,
            "top": 0.955,
            "wspace": 0.23,
            "hspace": 0.33,
        },
    )

    for ax, panel, panel_label in zip(
        axes.flat, PANELS, ["a", "b", "c", "d"]
    ):
        draw_panel(ax, df, *panel, y=y, panel_label=panel_label)

    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels(df["label"])
        ax.tick_params(axis="y", length=0, pad=4)
        for tick_label, family in zip(ax.get_yticklabels(), df["family"]):
            family = str(family)
            tick_label.set_color(MODEL_STYLES[family]["color"])
            if family in {"gru_1l", "tcn96_4l"}:
                tick_label.set_fontweight("bold")
    for ax in axes[:, 1]:
        ax.tick_params(axis="y", length=0, labelleft=False)

    out_pdf = OUT_DIR / "fig2_temporal_backbone_sci_candidate.pdf"
    out_png = OUT_DIR / "fig2_temporal_backbone_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
