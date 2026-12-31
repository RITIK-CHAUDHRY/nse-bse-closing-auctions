"""Draw both manuscript figures from the daily gaps and peer comparisons."""

import matplotlib

from .paths import FIGURES, R

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.65,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "axes.labelsize": 9.5,
        "lines.solid_capstyle": "round",
        "axes.axisbelow": True,
    }
)
ink = "#14293a"
red = "#ac4216"
teal = "#006562"


def export(fig, i):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"Figure{i}.png", dpi=380, facecolor="white")
    plt.close(fig)


def first(source=R / "dispersion_daily.csv"):
    d = pd.read_csv(source, parse_dates=["date"])
    c = ["2026-08-03", "2026-09-07", "2026-12-07"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.33, 4.55))
    fig.subplots_adjust(left=0.079, right=0.975, bottom=0.079, top=0.901, hspace=0.65)
    a.set_title(
        "A    Closing gap (bp), July 2024 to December 2026",
        fontsize=10.2,
        loc="left",
        pad=10,
        color=ink,
        weight="bold",
    )
    a.set_yscale("log", base=2)
    a.set_ylim(1.85, 79)
    a.set_yticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    a.set_xlim(d.date.iloc[0], d.date.iloc[-1])
    a.set_xticks(
        pd.to_datetime(
            ["2024-08-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-12-01"]
        ),
        ["Aug 24", "Jan 25", "Jul 25", "Jan 26", "Jul 26", "Dec 26"],
    )
    a.plot(d.date, d["median"], color=ink, lw=0.78)
    a.axvline(pd.Timestamp(c[0]), color=red, lw=0.9, ls="--")
    a.annotate(
        "3 August 2026",
        xy=(pd.Timestamp(c[0]), 34),
        xytext=(pd.Timestamp("2026-03-01"), 30),
        ha="right",
        size=9.5,
        color=red,
        arrowprops={"arrowstyle": "->", "lw": 0.95, "color": red},
    )
    b.set_title(
        "B    Opening gap (bp), May to December 2026",
        fontsize=10.2,
        loc="left",
        pad=10,
        color=ink,
        weight="bold",
    )
    b.set_ylim(0, 44)
    b.set_yticks([0, 10, 20, 30, 40])
    b.set_xlim(pd.Timestamp("2026-05-06"), d.date.iloc[-1])
    b.plot(d.date, d.open, color=teal, lw=0.88)
    b.set_xticks(
        pd.to_datetime(
            [
                "2026-" + s
                for s in [
                    "05-10",
                    "06-10",
                    "07-10",
                    "08-10",
                    "09-10",
                    "10-10",
                    "11-10",
                    "12-10",
                ]
            ]
        ),
        ["May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    )
    for s, txt in zip(c, ["3 Aug", "7 Sep", "7 Dec"]):
        b.axvline(pd.Timestamp(s), ymax=0.80, color=red, lw=0.9, ls="--")
        b.text(pd.Timestamp(s), 37.2, txt, color=red, size=9.0, ha="center")
    for ax in (a, b):
        ax.grid(axis="y", lw=0.35, color="#c3c9cb")
        ax.tick_params(colors=ink, labelsize=8.7)
    export(fig, 1)


def second(source=R / "other_openings.csv"):
    d = pd.read_csv(source).query("stage=='autumn'")
    fig, ax = plt.subplots(figsize=(6.33, 3.00))
    fig.subplots_adjust(left=0.222, right=0.955, bottom=0.248, top=0.847)
    ax.set_xlim(-8, 22)
    ax.set_ylim(-0.5, 3.56)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.set_yticks(
        [3, 2, 1, 0], ["All gaps", "At least 10 bp", "At least 25 bp", "At least 50 bp"]
    )
    ax.grid(axis="x", lw=0.38, color="#c3c9cb")
    ax.axvline(0, lw=0.95, color=ink)
    ax.set_xlabel("Observed rate minus comparison rate (percentage points)", labelpad=7)
    for k, offset, col, sym, tag in [
        ("switch", 0.145, ink, "o", "Higher price switches venue"),
        ("narrow", -0.145, red, "s", "Absolute gap narrows"),
    ]:
        v = d[d.metric.eq(k)].sort_values("threshold")
        ax.errorbar(
            v.est * 100,
            np.array([3, 2, 1, 0]) + offset,
            xerr=100 * np.vstack([v.est - v.lo, v.hi - v.est]),
            fmt=sym,
            color=col,
            ecolor=col,
            ms=5.1,
            capsize=3.3,
            lw=1.35,
            markeredgewidth=1,
            label=tag,
        )
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.395, 1.01),
        frameon=False,
        fontsize=9.3,
        handletextpad=0.35,
        columnspacing=1,
    )
    export(fig, 2)


if __name__ == "__main__":
    first()
    second()
