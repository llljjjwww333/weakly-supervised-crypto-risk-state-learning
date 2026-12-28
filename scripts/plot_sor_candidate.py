from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from figure_style import apply_apin_figure_style


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "summary"
OUT_DIR = ROOT / "figures" / "candidates"

XRP_COLOR = "#D55E00"
OTHER_COLOR = "#8A9AA5"
VARIANT_MARKERS = {"default": "o", "loose": "s", "strict": "^"}


def set_style() -> None:
    apply_apin_figure_style(label_size=7.0, tick_size=6.4, title_size=7.0, legend_size=6.0, axis_width=0.6)


def load_panel_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rel = pd.read_csv(SUMMARY / "sor_downstream_relationship.csv")
    proxy = rel.loc[rel["model"].eq("Proxy label")].copy()
    logreg = rel.loc[rel["model"].eq("LogReg + post-proc.")].copy()
    return proxy, logreg


def draw_panel(ax: plt.Axes, data: pd.DataFrame, title: str) -> None:
    for _, row in data.iterrows():
        asset = row["asset"]
        variant = row["label_variant"]
        is_xrp = asset == "XRP"
        ax.scatter(
            row["sor"],
            row["sig_risk_rate"],
            s=34 if not is_xrp else 42,
            marker=VARIANT_MARKERS[variant],
            facecolor=XRP_COLOR if is_xrp else "white",
            edgecolor=XRP_COLOR if is_xrp else OTHER_COLOR,
            linewidth=0.85,
            alpha=1.0 if is_xrp else 0.92,
            zorder=4 if is_xrp else 3,
        )
    ax.set_title(title, pad=5)
    ax.set_xlabel("Semantic Orientation Ratio")
    ax.set_ylim(-0.02, 0.92)
    ax.set_xlim(0.8, 6.65)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, color="#D8D8D8", linewidth=0.38, alpha=0.62)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    set_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proxy, logreg = load_panel_data()

    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.85), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.27, top=0.86, wspace=0.12)

    draw_panel(axes[0], proxy, "Proxy labels")
    draw_panel(axes[1], logreg, "LogReg + PP")
    axes[0].set_ylabel("Significant risk-layering rate")
    axes[1].set_ylabel("")
    axes[0].text(-0.22, 1.06, "a", transform=axes[0].transAxes, fontsize=8.4, fontweight="bold")
    axes[1].text(-0.10, 1.06, "b", transform=axes[1].transAxes, fontsize=8.4, fontweight="bold")

    # Label only the XRP cluster to avoid clutter while keeping the diagnostic point explicit.
    for ax, data in zip(axes, [proxy, logreg]):
        xrp = data.loc[data["asset"].eq("XRP")]
        anchor = xrp.loc[xrp["label_variant"].eq("default")].iloc[0]
        ax.annotate(
            "XRP",
            xy=(anchor["sor"], anchor["sig_risk_rate"]),
            xytext=(anchor["sor"] + 0.34, anchor["sig_risk_rate"] + 0.075),
            fontsize=6.3,
            fontweight="bold",
            color=XRP_COLOR,
            arrowprops={"arrowstyle": "-", "lw": 0.55, "color": XRP_COLOR, "alpha": 0.80},
        )

    group_handles = [
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor=XRP_COLOR,
            markeredgecolor=XRP_COLOR, markersize=4.8, label="XRP"
        ),
        mpl.lines.Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="white",
            markeredgecolor=OTHER_COLOR, markeredgewidth=0.9, markersize=4.8,
            label="Other assets"
        ),
    ]
    variant_handles = [
        mpl.lines.Line2D(
            [0], [0], marker=marker, color="none", markerfacecolor="white",
            markeredgecolor="#606060", markeredgewidth=0.9, markersize=4.5,
            label=variant
        )
        for variant, marker in VARIANT_MARKERS.items()
    ]
    fig.legend(
        handles=group_handles + variant_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.035),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.3,
    )

    out_pdf = OUT_DIR / "fig7_sor_anomaly_diagnostic_sci_candidate.pdf"
    out_png = OUT_DIR / "fig7_sor_anomaly_diagnostic_sci_candidate.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)
    print(out_png)


if __name__ == "__main__":
    main()
