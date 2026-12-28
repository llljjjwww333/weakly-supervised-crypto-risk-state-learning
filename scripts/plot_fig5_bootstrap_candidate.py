from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary"
OUT_DIR = ROOT / "figures" / "candidates"

ORDER = ["Proxy label", "LogReg + post-proc.", "HistGB + post-proc.", "Main GRU", "TCN-96x4"]
DRAW_ORDER = ["Proxy label", "LogReg + post-proc.", "TCN-96x4", "HistGB + post-proc.", "Main GRU"]
LABELS = {
    "Proxy label": "Proxy",
    "LogReg + post-proc.": "LogReg + PP",
    "HistGB + post-proc.": "HistGB + PP",
    "Main GRU": "Main GRU",
    "TCN-96x4": "TCN-96x4",
}
MODEL_STYLES = {
    "Proxy label": {
        "color": "#B0B0B0",
        "marker": "o",
        "linestyle": (0, (1.2, 1.6)),
        "filled": False,
    },
    "LogReg + post-proc.": {
        "color": "#8E8E8E",
        "marker": "s",
        "linestyle": "--",
        "filled": False,
    },
    "HistGB + post-proc.": {
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "-",
        "filled": True,
    },
    "Main GRU": {
        "color": "#0072B2",
        "marker": "D",
        "linestyle": "-",
        "filled": True,
    },
    "TCN-96x4": {
        "color": "#A0A0A0",
        "marker": "^",
        "linestyle": "-.",
        "filled": False,
    },
}


def set_style() -> None:
    apply_apin_figure_style(label_size=7.0, tick_size=6.4, title_size=7.0, legend_size=6.0, axis_width=0.6)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY / "bootstrap_block_sensitivity.csv")
    df = df.loc[df["model"].isin(ORDER)].copy()
    rows = []
    for model in DRAW_ORDER:
        sub = df.loc[df["model"].eq(model)].sort_values("bootstrap_block_size")
        rows.append({"model": model, "block": "nominal", "rate": float(sub["nominal_sig_risk_rate"].iloc[0])})
        for _, row in sub.iterrows():
            rows.append({"model": model, "block": f"{int(row['bootstrap_block_size'])}h", "rate": float(row["bootstrap_sig_risk_rate"])})
    out = pd.DataFrame(rows)
    out["block"] = pd.Categorical(out["block"], ["nominal", "12h", "24h", "48h", "72h"], ordered=True)
    return out.sort_values(["model", "block"]).reset_index(drop=True)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    x_labels = ["nominal", "12h", "24h", "48h", "72h"]
    x = np.arange(len(x_labels))

    fig, ax = plt.subplots(figsize=(6.35, 2.85))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.22, top=0.94)

    for model in ORDER:
        sub = df.loc[df["model"].eq(model)].sort_values("block")
        y = sub["rate"].to_numpy()
        style = MODEL_STYLES[model]
        marker_face = style["color"] if style["filled"] else "white"
        ax.plot(
            x,
            y,
            label=LABELS[model],
            color=style["color"],
            lw=0.90,
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=4.1,
            markerfacecolor=marker_face,
            markeredgecolor=style["color"],
            markeredgewidth=0.70,
            alpha=1.0 if style["filled"] else 0.90,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Significant risk-layering rate")
    ax.set_xlabel("Dependence specification", labelpad=5)
    ax.set_xlim(-0.15, len(x_labels) - 0.85)
    ax.set_ylim(-0.035, 0.82)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, axis="y", color="#D8D8D8", linewidth=0.38, alpha=0.65)
    ax.grid(False, axis="x")
    ax.axvline(0.5, color="#C8C8C8", linewidth=0.55, linestyle=(0, (2.0, 2.0)), zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        [LABELS[m] for m in ORDER],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=False,
        fontsize=6.0,
        handlelength=2.0,
        handletextpad=0.55,
        labelspacing=0.25,
        borderaxespad=0.0,
    )
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    out_pdf = OUT_DIR / "fig5_bootstrap_sensitivity_sci_candidate.pdf"
    out_png = OUT_DIR / "fig5_bootstrap_sensitivity_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
