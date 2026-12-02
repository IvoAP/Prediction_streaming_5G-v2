"""Bar charts of the mean |SHAP| share per KPI, with the interval across seeds.

Reads the per-seed attribution written by `Scripts/shap_analysis.py`. Each bar is
the mean over seeds and its whisker the 2.5th to 97.5th percentile over seeds, so
the figure shows the spread across runs and not only the central value. The files
land in `classes_{n}/{mode}/figures/`, next to the attribution table they read.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_CLASSES = (2, 4, 6)
SCENARIOS = ("Amazon Static", "Amazon Driving", "Netflix Static", "Netflix Driving")
DARK_COLOR = "#1F4E79"
LIGHT_COLOR = "#9DC3E6"
GRID_COLOR = "#DDDDDD"
ERROR_COLOR = "#333333"
CI_QUANTILES = (0.025, 0.975)
X_TICKS = np.arange(0, 31, 5)
X_LIMIT = (0, 34)
TICK_STEP = 5
TICK_PAD = 4
VALUE_OFFSET = 1.1
BAR_HEIGHT = 0.62
FIGURE_INCHES = (8.0934, 5.8834)
LAYOUT = {
    "left": 0.0729,
    "right": 0.9877,
    "bottom": 0.0884,
    "top": 0.9160,
    "wspace": 0.1924,
    "hspace": 0.1680,
}
TITLE_Y = 0.9820
TITLE_SIZE = 10
LABEL_SIZE = 9
VALUE_SIZE = 8
RESULTS_DIR = Path("Results") / "shap"
OUTPUT_DIR = RESULTS_DIR


def draw_panel(
    ax: plt.Axes,
    block: pd.DataFrame,
    title: str,
    show_xlabel: bool,
    x_ticks: np.ndarray,
    x_limit: tuple[float, float],
) -> None:
    """Draw one scenario panel: descending bars, the top KPI highlighted, and the seed interval."""
    grouped = block.groupby("feature")["share"]
    means = grouped.mean().sort_values(ascending=False) * 100
    low = grouped.quantile(CI_QUANTILES[0]).reindex(means.index).to_numpy() * 100
    high = grouped.quantile(CI_QUANTILES[1]).reindex(means.index).to_numpy() * 100

    positions = np.arange(len(means))[::-1]
    ax.barh(
        positions,
        means.to_numpy(),
        height=BAR_HEIGHT,
        color=[DARK_COLOR] + [LIGHT_COLOR] * (len(means) - 1),
    )
    ax.errorbar(
        means,
        positions,
        xerr=[means - low, high - means],
        fmt="none",
        ecolor=ERROR_COLOR,
        elinewidth=1.0,
        capsize=2.4,
        capthick=1.0,
    )
    for position, value in zip(positions, means):
        ax.text(
            value - VALUE_OFFSET,
            position,
            f"{value:.1f}",
            ha="right",
            va="center",
            color="white",
            fontsize=VALUE_SIZE,
            fontweight="bold",
        )

    ax.set_yticks(positions, means.index, fontsize=TITLE_SIZE)
    ax.set_xticks(x_ticks)
    ax.tick_params(axis="x", labelsize=TITLE_SIZE)
    ax.set_xlim(*x_limit)
    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.5)
    ax.set_axisbelow(True)
    if show_xlabel:
        ax.set_xlabel("Share of total mean |SHAP| (%)", fontsize=LABEL_SIZE)
    else:
        ax.tick_params(labelbottom=False)


def axis_span(frame: pd.DataFrame) -> tuple[np.ndarray, tuple[float, float]]:
    """Ticks and limits that cover the widest interval of the four panels."""
    peak = float(frame.groupby("feature")["share"].quantile(CI_QUANTILES[1]).max() * 100)
    if peak <= X_LIMIT[1]:
        return X_TICKS, X_LIMIT
    upper = int(np.ceil(peak / TICK_STEP) * TICK_STEP + TICK_PAD)
    return np.arange(0, upper - TICK_PAD + 1, TICK_STEP), (X_LIMIT[0], upper)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the per-KPI SHAP share figures.")
    parser.add_argument("--classes", type=int, nargs="+", choices=[2, 4, 6], default=list(DEFAULT_CLASSES),
                        help="Class counts to draw (default: %(default)s).")
    parser.add_argument("--smote", dest="use_smote", action="store_true",
                        help="Read the With_SMOTE results instead of Without_SMOTE.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="Directory holding classes_{n} (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Results root; each figure lands in classes_{n}/{mode}/figures (default: %(default)s).")
    return parser.parse_args()


def resolve_mode(use_smote: bool) -> str:
    return "With_SMOTE" if use_smote else "Without_SMOTE"


def main() -> None:
    args = parse_args()
    mode = resolve_mode(args.use_smote)
    balance_label = "with SMOTE" if args.use_smote else "without SMOTE"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=FIGURE_INCHES)
    figure.subplots_adjust(**LAYOUT)

    for num_classes in args.classes:
        figures_dir = args.output_dir / f"classes_{num_classes}" / mode / "figures"
        path = args.results_dir / f"classes_{num_classes}" / mode / "shap_importance.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found; run Scripts.shap_analysis for {num_classes} classes first")
        frame = pd.read_csv(path)
        missing = [scenario for scenario in SCENARIOS if scenario not in set(frame["scenario"])]
        if missing:
            raise SystemExit(f"{path} has no rows for: {', '.join(missing)}")
        figures_dir.mkdir(parents=True, exist_ok=True)
        x_ticks, x_limit = axis_span(frame)
        for ax, scenario in zip(axes.ravel(), SCENARIOS):
            draw_panel(
                ax,
                frame[frame["scenario"] == scenario],
                scenario,
                show_xlabel=ax in axes[1],
                x_ticks=x_ticks,
                x_limit=x_limit,
            )
        figure.suptitle(f"{num_classes} classes, {balance_label}", y=TITLE_Y, fontsize=TITLE_SIZE,
                        fontweight="bold")

        stem = figures_dir / f"shap_share_seed_interval_{num_classes}_classes_{mode}"
        figure.savefig(f"{stem}.png", dpi=300)
        figure.savefig(f"{stem}.pdf", dpi=300)
        print(f"-> {num_classes} classes: {stem}.png, {stem}.pdf")

        for ax in axes.ravel():
            ax.clear()

    plt.close(figure)


if __name__ == "__main__":
    main()
