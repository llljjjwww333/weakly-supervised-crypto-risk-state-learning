from __future__ import annotations

import matplotlib as mpl


def apply_apin_figure_style(
    *,
    label_size: float = 7.0,
    tick_size: float = 6.4,
    title_size: float = 7.0,
    legend_size: float = 6.2,
    axis_width: float = 0.6,
) -> None:
    """Match the submitted APIN figure typography: embedded Arial, quiet axes."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#303030",
            "axes.linewidth": axis_width,
            "axes.labelsize": label_size,
            "axes.titlesize": title_size,
            "xtick.labelsize": tick_size,
            "ytick.labelsize": tick_size,
            "legend.fontsize": legend_size,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "savefig.facecolor": "white",
        }
    )
