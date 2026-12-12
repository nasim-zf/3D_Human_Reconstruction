import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Output directory can be overridden with the OUTPUT_DIR environment variable.
# Default: outputs/figures_journal_final (relative to the project root).
OUTPUT = Path(
    os.environ.get(
        "OUTPUT_DIR",
        str(Path("outputs") / "figures_journal_final")
    )
)
OUTPUT.mkdir(parents=True, exist_ok=True)

THUMAN_CSV = OUTPUT / "Three_Method_Per_Sample_Metrics.csv"
ANCHOR_CSV = OUTPUT / "Anchor_Refinement_Per_Sample.csv"

DPI = 600
TOLERANCE = 0.0005

COLORS = {
    "Direct Dense": "#7FAAC5",
    "Without Graph": "#5798C4",
    "Full Model": "#F28E2B"
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "savefig.facecolor": "white",
    "figure.facecolor": "white"
})

EXPECTED = {
    "PVE_Direct": 0.117719,
    "PVE_NoGraph": 0.100337,
    "PVE_Full": 0.082366,

    "Chamfer_Direct": 0.042569,
    "Chamfer_NoGraph": 0.034622,
    "Chamfer_Full": 0.030056,

    "Edge_Direct": 0.003610,
    "Edge_NoGraph": 0.002551,
    "Edge_Full": 0.002568
}

EXPECTED_ANCHOR = {
    "Anchor_MPJPE_NoGraph": 0.109333,
    "Anchor_MPJPE_Full": 0.074607
}


def save_publication_figure(fig, filename):
    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        OUTPUT / f"{filename}.pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def validate_means(df, expected, title):
    print("\n" + title)
    print("-" * 60)

    failed = []

    for column, reference in expected.items():
        if column not in df.columns:
            raise KeyError(
                f"Missing column: {column}"
            )

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna().to_numpy()

        if len(values) == 0:
            raise ValueError(
                f"No valid values in {column}"
            )

        actual = float(values.mean())
        difference = abs(actual - reference)

        print(
            f"{column:25s} "
            f"Reference={reference:.6f} "
            f"Data={actual:.6f} "
            f"Difference={difference:.6f}"
        )

        if difference > TOLERANCE:
            failed.append(
                (column, reference, actual, difference)
            )

    if failed:
        message = "\n".join(
            f"{name}: manuscript={ref:.6f}, "
            f"data={actual:.6f}, difference={diff:.6f}"
            for name, ref, actual, diff in failed
        )

        raise ValueError(
            "The calculated data do not match the "
            "manuscript reference values.\n" + message
        )

    print("Validation passed.")


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.65,
        alpha=0.65
    )

    ax.set_axisbelow(True)


def figure_1_anchor_refinement():
    if not ANCHOR_CSV.exists():
        raise FileNotFoundError(
            f"Anchor CSV not found: {ANCHOR_CSV}"
        )

    df = pd.read_csv(ANCHOR_CSV)

    validate_means(
        df,
        EXPECTED_ANCHOR,
        "ANCHOR MPJPE VALIDATION"
    )

    columns = [
        "Anchor_MPJPE_NoGraph",
        "Anchor_MPJPE_Full"
    ]

    labels = [
        "Without Graph",
        "Full Model"
    ]

    colors = [
        COLORS["Without Graph"],
        COLORS["Full Model"]
    ]

    data = [
        df[c].dropna().to_numpy()
        for c in columns
    ]

    if len(data[0]) != 152 or len(data[1]) != 152:
        raise ValueError(
            "Anchor figure must contain 152 paired samples."
        )

    fig, ax = plt.subplots(
        figsize=(8.6, 5.4)
    )

    rng = np.random.default_rng(42)

    x_positions = [1, 2]

    for i in range(len(data[0])):
        ax.plot(
            [1, 2],
            [data[0][i], data[1][i]],
            color="#A8A8A8",
            linewidth=0.55,
            alpha=0.12,
            zorder=1
        )

    for i, values in enumerate(data):
        jitter = rng.normal(
            0,
            0.045,
            size=len(values)
        )

        ax.scatter(
            x_positions[i] + jitter,
            values,
            s=17,
            color=colors[i],
            alpha=0.58,
            edgecolors="none",
            zorder=3
        )

    bp = ax.boxplot(
        data,
        positions=x_positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 1.7
        },
        whiskerprops={
            "color": "black",
            "linewidth": 1.0
        },
        capprops={
            "color": "black",
            "linewidth": 1.0
        },
        boxprops={
            "color": "black",
            "linewidth": 1.0
        }
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.16)

    for x, reference, color in zip(
        x_positions,
        [
            EXPECTED_ANCHOR["Anchor_MPJPE_NoGraph"],
            EXPECTED_ANCHOR["Anchor_MPJPE_Full"]
        ],
        colors
    ):
        ax.scatter(
            x,
            reference,
            marker="D",
            s=42,
            color=color,
            edgecolors="black",
            linewidths=0.65,
            zorder=5
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Anchor MPJPE")

    ax.set_title(
        "Effect of Graph Refinement on Anchor Accuracy",
        fontweight="bold",
        pad=13
    )

    ax.text(
        0.98,
        0.97,
        "n = 152\n"
        "Without Graph: 0.109333\n"
        "Full Model: 0.074607",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        linespacing=1.5,
        bbox={
            "boxstyle": "square,pad=0.45",
            "facecolor": "white",
            "edgecolor": "#BDBDBD",
            "linewidth": 0.8,
            "alpha": 0.96
        }
    )

    clean_axis(ax)

    ax.set_xlim(0.55, 2.45)
    ax.set_ylim(
        bottom=0,
        top=max(
            np.max(data[0]),
            np.max(data[1])
        ) * 1.12
    )

    fig.tight_layout()

    save_publication_figure(
        fig,
        "Figure_1_Graph_Refinement_Anchor_Accuracy"
    )


def figure_2_three_method_comparison():
    if not THUMAN_CSV.exists():
        raise FileNotFoundError(
            f"THuman CSV not found: {THUMAN_CSV}"
        )

    df = pd.read_csv(THUMAN_CSV)

    validate_means(
        df,
        EXPECTED,
        "THREE-METHOD METRIC VALIDATION"
    )

    if len(df) != 152:
        raise ValueError(
            f"Expected 152 THuman samples, found {len(df)}"
        )

    panels = [
        {
            "title": "PVE",
            "ylabel": "PVE",
            "columns": [
                "PVE_Direct",
                "PVE_NoGraph",
                "PVE_Full"
            ],
            "means": [
                0.117719,
                0.100337,
                0.082366
            ]
        },
        {
            "title": "Chamfer Distance",
            "ylabel": "Chamfer distance",
            "columns": [
                "Chamfer_Direct",
                "Chamfer_NoGraph",
                "Chamfer_Full"
            ],
            "means": [
                0.042569,
                0.034622,
                0.030056
            ]
        },
        {
            "title": "Edge-length Error",
            "ylabel": "Edge-length error",
            "columns": [
                "Edge_Direct",
                "Edge_NoGraph",
                "Edge_Full"
            ],
            "means": [
                0.003610,
                0.002551,
                0.002568
            ]
        }
    ]

    method_names = [
        "Direct Dense",
        "Without Graph",
        "Full Model"
    ]

    method_colors = [
        COLORS["Direct Dense"],
        COLORS["Without Graph"],
        COLORS["Full Model"]
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.8, 4.65)
    )

    for ax, panel in zip(axes, panels):
        data = [
            df[column].dropna().to_numpy()
            for column in panel["columns"]
        ]

        if any(len(x) != 152 for x in data):
            raise ValueError(
                f"Invalid sample count in {panel['title']}"
            )

        positions = [1, 2, 3]

        violins = ax.violinplot(
            data,
            positions=positions,
            widths=0.72,
            showmeans=False,
            showmedians=False,
            showextrema=False
        )

        for body, color in zip(
            violins["bodies"],
            method_colors
        ):
            body.set_facecolor(color)
            body.set_edgecolor("#555555")
            body.set_alpha(0.36)
            body.set_linewidth(0.65)

        boxes = ax.boxplot(
            data,
            positions=positions,
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "black",
                "linewidth": 1.5
            },
            whiskerprops={
                "color": "black",
                "linewidth": 0.8
            },
            capprops={
                "color": "black",
                "linewidth": 0.8
            },
            boxprops={
                "color": "black",
                "linewidth": 0.8
            }
        )

        for box in boxes["boxes"]:
            box.set_facecolor("white")
            box.set_alpha(0.95)

        for x, mean, color in zip(
            positions,
            panel["means"],
            method_colors
        ):
            ax.scatter(
                x,
                mean,
                marker="D",
                s=30,
                color=color,
                edgecolors="black",
                linewidths=0.55,
                zorder=5
            )

        ax.set_title(
            panel["title"],
            fontweight="bold",
            pad=10
        )

        ax.set_ylabel(panel["ylabel"])

        ax.set_xticks(positions)
        ax.set_xticklabels(
            method_names,
            rotation=16,
            ha="right"
        )

        ax.set_xlim(0.45, 3.55)

        ax.text(
            1, 0.985, "n=152",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5
        )

        ax.text(
            2, 0.985, "n=152",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5
        )

        ax.text(
            3, 0.985, "n=152",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5
        )

        clean_axis(ax)

    fig.suptitle(
        "Quantitative Comparison of Three Reconstruction Strategies",
        fontsize=12,
        fontweight="bold",
        y=1.015
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96],
        w_pad=1.7
    )

    save_publication_figure(
        fig,
        "Figure_2_Three_Method_Quantitative_Comparison"
    )


def main():
    print("=" * 65)
    print("PUBLICATION FIGURES")
    print("=" * 65)

    figure_1_anchor_refinement()

    print(
        "\nFigure 1 saved: "
        "Figure_1_Graph_Refinement_Anchor_Accuracy"
    )

    figure_2_three_method_comparison()

    print(
        "\nFigure 2 saved: "
        "Figure_2_Three_Method_Quantitative_Comparison"
    )

    print("\nAll figures saved in:")
    print(OUTPUT)

    print("\nFormats: PNG 600 DPI and PDF")
    print("All manuscript reference means were validated.")


main()
