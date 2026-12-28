from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary"
OUT_DIR = ROOT / "figures" / "candidates"

MODELS = ["LogReg", "GRU"]
MODEL_STYLES = {
    "LogReg": {"color": "#4A4A4A", "marker": "o"},
    "GRU": {"color": "#0072B2", "marker": "D"},
}
VARIANTS = [
    ("No drawdown feature", "Feature-side removal"),
    ("No drawdown rule", "Label-side removal"),
]


def set_style() -> None:
    apply_apin_figure_style(
        label_size=7.0,
        tick_size=6.3,
        title_size=7.0,
        legend_size=6.1,
        axis_width=0.6,
    )


def load_data() -> pd.DataFrame:
    manifest = pd.read_csv(SUMMARY / "results_manifest.csv")
    rows = [
        ("LogReg", "Default", 0.76973843921074, 15 / 21),
        ("GRU", "Default", 0.6651319707058583, 16 / 21),
    ]
    mapping = {
        "btc_logreg_no_drawdown_feature": ("LogReg", "No drawdown feature"),
        "btc_gru_no_drawdown_feature": ("GRU", "No drawdown feature"),
        "btc_logreg_no_drawdown_rule": ("LogReg", "No drawdown rule"),
        "btc_gru_no_drawdown_rule": ("GRU", "No drawdown rule"),
    }
    for exp_id, (model, variant) in mapping.items():
        row = manifest.loc[manifest["experiment_id"].eq(exp_id)].iloc[0]
        rows.append(
            (
                model,
                variant,
                float(row["macro_f1"]),
                float(row["sig_risk_rate"]),
            )
        )
    return pd.DataFrame(
        rows,
        columns=["model", "variant", "macro_f1", "sig_risk_rate"],
    )


def draw_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    variant: str,
    title: str,
    panel_label: str,
) -> None:
    for model in MODELS:
        style = MODEL_STYLES[model]
        sub = data.loc[data["model"].eq(model)].set_index("variant")
        x0 = float(sub.loc["Default", "macro_f1"])
        y0 = float(sub.loc["Default", "sig_risk_rate"])
        x1 = float(sub.loc[variant, "macro_f1"])
        y1 = float(sub.loc[variant, "sig_risk_rate"])

        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 1.05,
                "color": style["color"],
                "alpha": 0.82,
                "shrinkA": 7,
                "shrinkB": 7,
                "mutation_scale": 8,
            },
            zorder=1,
        )
        ax.scatter(
            x0,
            y0,
            s=48,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="white",
            linewidth=0.65,
            zorder=3,
        )
        ax.scatter(
            x1,
            y1,
            s=48,
            marker=style["marker"],
            facecolor="white",
            edgecolor=style["color"],
            linewidth=1.15,
            zorder=3,
        )

        dx = x1 - x0
        dy_pp = (y1 - y0) * 100
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2
        offset_y = 0.055 if model == "LogReg" else -0.060
        offset_x = 0.0
        if variant == "No drawdown rule":
            offset_x = 0.030 if model == "LogReg" else -0.035
        ax.text(
            mid_x + offset_x,
            mid_y + offset_y,
            f"{model}: ΔF1 {dx:+.3f}\nΔrisk {dy_pp:+.1f} pp",
            color=style["color"],
            fontsize=5.5,
            ha="center",
            va="center",
            linespacing=1.05,
        )

    ax.set_title(title, pad=7, fontweight="bold")
    ax.text(
        -0.12,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.set_xlim(0.59, 0.90)
    ax.set_ylim(0.08, 0.82)
    ax.set_xlabel("Proxy-label macro-F1")
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, color="#D8D8D8", linewidth=0.38, alpha=0.62)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.02, 3.0),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.225,
        top=0.865,
        wspace=0.20,
    )

    for ax, (variant, title), panel_label in zip(
        axes,
        VARIANTS,
        ["a", "b"],
    ):
        draw_panel(ax, data, variant, title, panel_label)

    axes[0].set_ylabel("Significant risk-layering rate")
    axes[1].tick_params(axis="y", labelleft=False)

    model_handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker=MODEL_STYLES[model]["marker"],
            color=MODEL_STYLES[model]["color"],
            linestyle="-",
            markerfacecolor=MODEL_STYLES[model]["color"],
            markeredgecolor="white",
            markersize=5.0,
            linewidth=0.9,
            label=model,
        )
        for model in MODELS
    ]
    state_handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="#5A5A5A",
            linestyle="none",
            markerfacecolor="#5A5A5A",
            markeredgecolor="white",
            markersize=4.8,
            label="Default",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="#5A5A5A",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#5A5A5A",
            markersize=4.8,
            label="Ablated",
        ),
    ]
    fig.legend(
        handles=model_handles + state_handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.035),
        ncol=4,
        frameon=False,
        columnspacing=1.35,
        handletextpad=0.35,
    )

    out_pdf = OUT_DIR / "fig6_drawdown_deconfounding_sci_candidate.pdf"
    out_png = OUT_DIR / "fig6_drawdown_deconfounding_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
