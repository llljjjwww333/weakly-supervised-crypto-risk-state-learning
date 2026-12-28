from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.utils.io import ensure_dir


EXTENDED_MODELS = [
    "LogReg + post-proc.",
    "HistGB + post-proc.",
    "Main GRU",
    "TCN-96x4",
    "Transformer-2L",
]

MODEL_COLORS = {
    "Proxy label": "#6A8CAF",
    "LogReg + post-proc.": "#C99700",
    "HistGB + post-proc.": "#C44E52",
    "Main GRU": "#2F5DA8",
    "TCN-96x4": "#59A14F",
    "Transformer-2L": "#8C6BB1",
}

SOURCE_ORDER = ["proxy_label", "logreg_postproc", "main_gru"]
SOURCE_LABELS = {
    "proxy_label": "Proxy label",
    "logreg_postproc": "LogReg + post-proc.",
    "main_gru": "Main GRU",
}
STATE_ORDER = ["bear", "neutral", "bull"]
STATE_LABELS = ["Bear", "Neutral", "Bull"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Version13 main manuscript figures.")
    parser.add_argument("--summary_dir", default="experiments/summary")
    parser.add_argument("--output_dir", default="figures/main")
    return parser.parse_args()


def _style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="DejaVu Serif",
        rc={
            "figure.titlesize": 13.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9.2,
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "axes.facecolor": "#FBFBF8",
            "figure.facecolor": "white",
            "axes.edgecolor": "#D0D0CC",
            "grid.color": "#DADAD4",
        },
    )


def _load_btc_extended(summary_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(summary_dir / "results_manifest.csv")
    df = manifest.loc[
        (manifest["experiment_group"] == "benchmark_main")
        & (manifest["asset"] == "BTC")
        & (manifest["model"].isin(EXTENDED_MODELS))
    , ["model", "macro_f1", "switch_day", "risk_order_rate", "sig_risk_rate", "bootstrap_rate"]].copy()
    df["model"] = pd.Categorical(df["model"], categories=EXTENDED_MODELS, ordered=True)
    return df.sort_values("model").reset_index(drop=True)


def plot_ranking_reversal_heatmap(summary_dir: Path, output_dir: Path) -> None:
    df = _load_btc_extended(summary_dir)
    metric_map = {
        "Fit": ("macro_f1", False),
        "Smooth": ("switch_day", True),
        "Risk\norder": ("risk_order_rate", False),
        "Nominal\nsig.-risk": ("sig_risk_rate", False),
        "Bootstrap\nsig.-risk": ("bootstrap_rate", False),
    }

    rank_matrix = []
    annot_matrix: list[list[str]] = []
    for _, row in df.iterrows():
        annot_row = []
        rank_row = []
        for _, (column, lower_is_better) in metric_map.items():
            series = df[column].astype(float)
            ascending = lower_is_better
            ranks = series.rank(method="min", ascending=ascending)
            rank_value = int(ranks.loc[row.name])
            rank_row.append(rank_value)
            annot_row.append(f"#{rank_value}")
        rank_matrix.append(rank_row)
        annot_matrix.append(annot_row)

    heatmap_df = pd.DataFrame(rank_matrix, index=df["model"].astype(str), columns=list(metric_map.keys()))
    annot_df = pd.DataFrame(annot_matrix, index=heatmap_df.index, columns=heatmap_df.columns)

    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    fig.subplots_adjust(left=0.22, right=0.95, top=0.84, bottom=0.16)
    cmap = sns.blend_palette(["#1c3557", "#4f79a7", "#c7d8a8", "#f6f1cf"], as_cmap=True)
    hm = sns.heatmap(
        heatmap_df,
        ax=ax,
        cmap=cmap,
        vmin=1,
        vmax=len(heatmap_df.index),
        cbar_kws={"label": "Rank (lower is better)", "ticks": list(range(1, len(heatmap_df.index) + 1))},
        linewidths=1.2,
        linecolor="white",
        annot=annot_df,
        fmt="",
        annot_kws={"fontsize": 10.2, "ha": "center", "va": "center", "fontweight": "bold"},
    )
    for text in hm.texts:
        value = int(text.get_text().replace("#", ""))
        text.set_color("white" if value <= 2 else "#24384d")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    fig.savefig(output_dir / "fig3_extended_pool_ranking_reversal_heatmap.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fig3_extended_pool_ranking_reversal_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_semantics_multipanel(summary_dir: Path, output_dir: Path) -> None:
    return_df = pd.read_csv(summary_dir / "btc_economic_meaning_extended" / "by_period_summary.csv")
    risk_df = pd.read_csv(summary_dir / "btc_risk_state_semantics_extended" / "by_period_summary.csv")
    for frame in [return_df, risk_df]:
        frame = frame.loc[frame["source"].isin(SOURCE_ORDER)].copy()
    return_df = return_df.loc[return_df["source"].isin(SOURCE_ORDER)].copy()
    risk_df = risk_df.loc[risk_df["source"].isin(SOURCE_ORDER)].copy()
    for frame in [return_df, risk_df]:
        frame["source"] = pd.Categorical(frame["source"], categories=SOURCE_ORDER, ordered=True)
        frame["state_label"] = pd.Categorical(frame["state_label"], categories=STATE_ORDER, ordered=True)
    periods = sorted(return_df["period"].unique().tolist())
    period_labels = ["2025-H1", "2025-H2", "2026-YTD"]
    metric_specs = [
        (return_df, "future_return_72_mean", "72h return semantics", "RdBu_r", True),
        (risk_df, "future_vol_24_mean", "24h volatility semantics", "YlOrRd", False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.8))
    fig.subplots_adjust(left=0.08, right=0.94, top=0.88, bottom=0.12, wspace=0.10, hspace=0.22)

    for row_idx, (source_df, metric, row_title, cmap, centered) in enumerate(metric_specs):
        values = source_df[metric].astype(float)
        if centered:
            vmax = float(values.abs().max())
            vmin = -vmax
            center = 0.0
        else:
            vmin = float(values.min())
            vmax = float(values.max())
            center = None

        for col_idx, source in enumerate(SOURCE_ORDER):
            ax = axes[row_idx, col_idx]
            subset = source_df.loc[source_df["source"] == source]
            matrix = subset.pivot(index="period", columns="state_label", values=metric).reindex(index=periods, columns=STATE_ORDER)
            annot = matrix.map(lambda x: f"{float(x)*100:.1f}%" if pd.notna(x) else "")
            sns.heatmap(
                matrix,
                ax=ax,
                cmap=cmap,
                center=center,
                vmin=vmin,
                vmax=vmax,
                cbar=False,
                linewidths=1.0,
                linecolor="white",
                annot=annot,
                fmt="",
                annot_kws={"fontsize": 8.0},
            )
            if row_idx == 0:
                ax.set_title(SOURCE_LABELS[source], pad=8)
            if col_idx == 0:
                ax.set_ylabel(row_title)
                ax.set_yticklabels(period_labels, rotation=0)
            else:
                ax.set_ylabel("")
                ax.set_yticklabels([])
            if row_idx == 1:
                ax.set_xticklabels(STATE_LABELS, rotation=0)
            else:
                ax.set_xticklabels([])
            ax.set_xlabel("")
            ax.tick_params(length=0)

    fig.savefig(output_dir / "fig4_return_unstable_vs_risk_stable.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fig4_return_unstable_vs_risk_stable.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_block_size_slopegraph(summary_dir: Path, output_dir: Path) -> None:
    df = pd.read_csv(summary_dir / "bootstrap_block_sensitivity.csv")
    df = df.loc[df["model"].isin(["Proxy label", "LogReg + post-proc.", "HistGB + post-proc.", "Main GRU", "TCN-96x4"])].copy()
    order = ["Proxy label", "LogReg + post-proc.", "HistGB + post-proc.", "Main GRU", "TCN-96x4"]
    x_labels = ["nominal", "12h", "24h", "48h", "72h"]
    x_positions = np.arange(len(x_labels))

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.20)

    for model in order:
        group = df.loc[df["model"] == model].sort_values("bootstrap_block_size")
        y_values = [float(group["nominal_sig_risk_rate"].iloc[0]), *group["bootstrap_sig_risk_rate"].astype(float).tolist()]
        ax.plot(
            x_positions,
            y_values,
            marker="o",
            markersize=5.8,
            linewidth=2.0,
            color=MODEL_COLORS[model],
            alpha=0.96,
            label=model,
        )
        ax.scatter([x_positions[0]], [y_values[0]], marker="D", s=42, color=MODEL_COLORS[model], zorder=4)

    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(0.0, 0.82)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Significant risk-layering rate")
    ax.set_xlabel("Significance criterion")
    ax.grid(axis="y", linewidth=0.6, alpha=0.30)
    ax.grid(axis="x", linewidth=0.4, alpha=0.10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)

    fig.savefig(output_dir / "fig5_block_bootstrap_slopegraph.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fig5_block_bootstrap_slopegraph.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_selector_matrix(summary_dir: Path, output_dir: Path) -> None:
    selection = pd.read_csv(summary_dir / "evaluation_framework_increment" / "framework_selection_comparison.csv")
    selection = selection.loc[selection["framework"] != "semantic_protocol"].copy()

    framework_labels = {
        "classification_only": "C only",
        "ct_topsis_mcdm": "C+T TOPSIS",
        "ct_weighted_mcdm": "C+T weighted",
        "cts_weighted_oracle": "C+T+S weighted",
    }
    pool_labels = {
        "btc_extended": "BTC extended",
        "cross_asset_common": "Five-asset common",
    }
    method_order = ["logreg", "logreg_postproc", "histgb_postproc", "main_gru", "main_lstm", "tcn_96x4"]
    method_labels = {
        "logreg": "LogReg",
        "logreg_postproc": "LogReg+post",
        "histgb_postproc": "HistGB+post",
        "main_gru": "GRU",
        "main_lstm": "LSTM",
        "tcn_96x4": "TCN",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.94, top=0.82, bottom=0.20, wspace=0.18)

    for ax, pool in zip(axes, ["btc_extended", "cross_asset_common"]):
        pool_df = selection.loc[selection["pool"] == pool].copy()
        matrix = pd.DataFrame(0.0, index=list(framework_labels.values()), columns=[method_labels[m] for m in method_order])
        annotations = pd.DataFrame("", index=matrix.index, columns=matrix.columns)

        for framework_key, framework_label in framework_labels.items():
            rows = pool_df.loc[pool_df["framework"] == framework_key].copy()
            for method_key, sub in rows.groupby("selected_method"):
                if method_key not in method_order:
                    continue
                col = method_labels[method_key]
                count = len(sub)
                regret = float(sub["semantic_regret_vs_protocol"].mean())
                matrix.loc[framework_label, col] = regret
                if pool == "btc_extended":
                    annotations.loc[framework_label, col] = f"pick\n{regret:.3f}"
                else:
                    annotations.loc[framework_label, col] = f"{count}/5\n{regret:.3f}"

        sns.heatmap(
            matrix,
            ax=ax,
            cmap=sns.color_palette("rocket_r", as_cmap=True),
            vmin=0.0,
            vmax=float(selection["semantic_regret_vs_protocol"].max()),
            linewidths=1.1,
            linecolor="white",
            annot=annotations,
            fmt="",
            annot_kws={"fontsize": 8.1},
            cbar=ax is axes[-1],
            cbar_kws={"label": "Semantic regret"} if ax is axes[-1] else None,
        )
        ax.set_title(pool_labels[pool])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0, length=0)

    axes[0].set_ylabel("Selector")
    fig.suptitle("Conventional selectors often collapse to the same picked model", y=0.95)
    fig.savefig(output_dir / "fig6_selector_pick_matrix.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fig6_selector_pick_matrix.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_drawdown_dumbbell(summary_dir: Path, output_dir: Path) -> None:
    manifest = pd.read_csv(summary_dir / "results_manifest.csv")
    df = manifest.loc[manifest["experiment_group"] == "drawdown_deconfounding", ["experiment_id", "model", "macro_f1", "sig_risk_rate"]].copy()

    rows = [
        ("LogReg", "Default", 0.769738, 15 / 21),
        ("GRU", "Default", 0.665132, 16 / 21),
        ("LogReg", "No drawdown feature", df.loc[df["experiment_id"] == "btc_logreg_no_drawdown_feature", "macro_f1"].iloc[0], df.loc[df["experiment_id"] == "btc_logreg_no_drawdown_feature", "sig_risk_rate"].iloc[0]),
        ("GRU", "No drawdown feature", df.loc[df["experiment_id"] == "btc_gru_no_drawdown_feature", "macro_f1"].iloc[0], df.loc[df["experiment_id"] == "btc_gru_no_drawdown_feature", "sig_risk_rate"].iloc[0]),
        ("LogReg", "No drawdown rule", df.loc[df["experiment_id"] == "btc_logreg_no_drawdown_rule", "macro_f1"].iloc[0], df.loc[df["experiment_id"] == "btc_logreg_no_drawdown_rule", "sig_risk_rate"].iloc[0]),
        ("GRU", "No drawdown rule", df.loc[df["experiment_id"] == "btc_gru_no_drawdown_rule", "macro_f1"].iloc[0], df.loc[df["experiment_id"] == "btc_gru_no_drawdown_rule", "sig_risk_rate"].iloc[0]),
    ]
    plot_df = pd.DataFrame(rows, columns=["family", "variant", "macro_f1", "sig_risk_rate"])

    colors = {
        "Default": "#1F1F1F",
        "No drawdown feature": "#4C78A8",
        "No drawdown rule": "#C44E52",
    }
    markers = {"LogReg": "o", "GRU": "D"}

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.84, bottom=0.26)
    ax.set_facecolor("#FCFCF8")

    for family in ["LogReg", "GRU"]:
        subset = plot_df.loc[plot_df["family"] == family].set_index("variant")
        default_x = float(subset.loc["Default", "macro_f1"])
        default_y = float(subset.loc["Default", "sig_risk_rate"])

        for variant in ["No drawdown feature", "No drawdown rule"]:
            x = float(subset.loc[variant, "macro_f1"])
            y = float(subset.loc[variant, "sig_risk_rate"])
            ax.annotate(
                "",
                xy=(x, y),
                xytext=(default_x, default_y),
                arrowprops={
                    "arrowstyle": "-|>",
                    "lw": 1.9,
                    "color": colors[variant],
                    "alpha": 0.78,
                    "shrinkA": 7,
                    "shrinkB": 7,
                },
                zorder=1,
            )

        for variant in ["Default", "No drawdown feature", "No drawdown rule"]:
            row = subset.loc[variant]
            ax.scatter(
                float(row["macro_f1"]),
                float(row["sig_risk_rate"]),
                s=86,
                marker=markers[family],
                color=colors[variant],
                edgecolor="white",
                linewidth=0.9,
                zorder=3,
            )

        ax.text(
            default_x + (0.006 if family == "LogReg" else -0.006),
            default_y + (0.018 if family == "LogReg" else -0.030),
            family,
            fontsize=9.2,
            color="#2a2a2a",
            ha="left" if family == "LogReg" else "right",
            va="center",
        )

    ax.set_xlim(0.60, 0.89)
    ax.set_ylim(0.10, 0.82)
    ax.set_xlabel("Macro-F1")
    ax.set_ylabel("Significant risk-layering rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(linewidth=0.6, alpha=0.30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    variant_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["Default"], markeredgecolor="white", markersize=7.5, label="Default"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["No drawdown feature"], markeredgecolor="white", markersize=7.5, label="No drawdown feature"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["No drawdown rule"], markeredgecolor="white", markersize=7.5, label="No drawdown rule"),
    ]
    family_handles = [
        Line2D([0], [0], marker=markers["LogReg"], color="#6a6a6a", linestyle="", markerfacecolor="white", markeredgecolor="#6a6a6a", markersize=7.5, label="LogReg"),
        Line2D([0], [0], marker=markers["GRU"], color="#6a6a6a", linestyle="", markerfacecolor="white", markeredgecolor="#6a6a6a", markersize=7.5, label="GRU"),
    ]
    legend1 = ax.legend(handles=variant_handles, loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0.00, -0.18))
    ax.add_artist(legend1)
    ax.legend(handles=family_handles, loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.00, -0.18))
    fig.savefig(output_dir / "fig7_drawdown_deconfounding_dumbbell.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "fig7_drawdown_deconfounding_dumbbell.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    summary_dir = Path(args.summary_dir)
    output_dir = ensure_dir(args.output_dir)
    _style()
    plot_ranking_reversal_heatmap(summary_dir, output_dir)
    plot_semantics_multipanel(summary_dir, output_dir)
    plot_block_size_slopegraph(summary_dir, output_dir)
    plot_selector_matrix(summary_dir, output_dir)
    plot_drawdown_dumbbell(summary_dir, output_dir)


if __name__ == "__main__":
    main()
