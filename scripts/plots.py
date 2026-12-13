"""Render numerical checks for Figures 4, 5 and 8 from rebuilt coordinates."""
from pathlib import Path
import sys, argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations
from results import SIGNALS, MODELS, read


def heat(axis, values, x, y, low, high, title):
    z = np.array(values)
    img = axis.imshow(z, cmap="OrRd", aspect="auto", vmin=low, vmax=high)
    axis.set_xticks(range(len(x)), x, rotation=28, ha="right")
    axis.set_yticks(range(len(y)), y)
    axis.set_title(title, loc="left")
    for (i, j), v in np.ndenumerate(z):
        axis.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if v > low + 0.64 * (high - low) else "#301806",
        )
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    values = {(r["group"], r["key"]): float(r["value"]) for r in read(a.results / "values.csv")}
    scatter = read(a.results / "scattering.csv")
    m = [r["material"] for r in scatter]
    models = ["Echo", "Bat", "AHMF"]
    signals = ["LFM", "ESS", "MLS", "Speech"]
    path = a.results / "plots"
    path.mkdir()
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    heat(
        ax,
        [[values["F4", "/".join([name, s, n])] for s in SIGNALS for n in MODELS] for name in m],
        [s + " " + n for s in signals for n in models],
        m,
        0,
        0.62,
        "RMSE increase over Gypsum Board (m)",
    )
    fig.savefig(path / "F4.png", dpi=160)
    plt.close(fig)
    fig, axs = plt.subplots(
        1, 2, figsize=(12, 3.1), gridspec_kw={"width_ratios": [3, 6]}, layout="constrained"
    )
    for ax, group, rows, cols, rl, cl, title in [
        (axs[0], "F5a", SIGNALS, MODELS, signals, models, "Across networks"),
        (axs[1], "F5b", MODELS, SIGNALS, models, signals, "Across signals"),
    ]:
        heat(
            ax,
            [[values[group, "/".join([x, a, b])] for a, b in combinations(cols, 2)] for x in rows],
            [a + " / " + b for a, b in combinations(cl, 2)],
            rl,
            0.75,
            1,
            title + " · Spearman ρ",
        )
    fig.savefig(path / "F5.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for i, r in enumerate(scatter, 2):
        x = float(r["decimal"])
        y = float(r["Gamma"])
        ax.scatter(x, y, s=44)
        ax.annotate(
            "m" + str(i),
            (x, y),
            xytext=(-25, 6 if i == 10 else -12) if i in (7, 10) else (6, 3),
            textcoords="offset points",
        )
    ax.set(
        xlabel="Mean absolute scattering deviation",
        ylabel="Γ",
        title="Average ranks at nominal precision · ρ = %.3f"
        % values["F8", "decimal_average_ranks"],
    )
    fig.savefig(path / "F8.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
