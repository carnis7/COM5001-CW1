"""
eda.py - exploratory data analysis figures for Section 3.

Produces:
  outputs/fig1_price_distribution.png   price vs log(price) distribution
  outputs/fig2_depreciation_curves.png  share of value retained by age, premium vs mainstream
  outputs/fig3_listings_per_model.png   long tail of listings per car model (relevant to Scenario B)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import build_dataset  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PREMIUM = ["Audi", "BMW", "Mercedes"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def fig_price_distribution(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].hist(df["price"] / 1000, bins=80, color=BLUE, edgecolor="white", linewidth=0.4)
    axes[0].set(title="Price (skewness {:.2f})".format(df["price"].skew()),
                xlabel="Asking price (£ thousands)", ylabel="Number of listings")
    axes[1].hist(df["log_price"], bins=80, color=BLUE, edgecolor="white", linewidth=0.4)
    for ax in axes:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].set(title="log(price) (skewness {:.2f})".format(df["log_price"].skew()),
                xlabel="Natural log of asking price", ylabel="")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.suptitle("Figure 1: Log transformation removes the right skew in price", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_depreciation(df, out):
    d = df[df["age"] <= 10].copy()
    d["group"] = np.where(d["brand"].isin(PREMIUM), "Premium (Audi, BMW, Mercedes)", "Mainstream (other six brands)")
    med = d.groupby(["group", "age"])["price"].median().unstack(0)
    share = med / med.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for col, colour in zip(share.columns, [ORANGE, BLUE]):
        ax.plot(share.index, share[col], color=colour, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=col)
    # direct labels (secondary encoding so identity is not colour-alone)
    ax.annotate("Premium", (3, share.iloc[3, 1]), xytext=(4, 8), textcoords="offset points", color=INK, fontsize=9)
    ax.annotate("Mainstream", (3, share.iloc[3, 0]), xytext=(-4, -16), textcoords="offset points",
                color=INK, fontsize=9, ha="right")
    ax.set(xlabel="Car age (years, relative to 2020)", ylabel="Median price as % of age-0 median",
           xticks=range(0, 11), ylim=(0, 105))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK2)
    ax.set_title("Figure 2: Most depreciation happens in the first two years",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return share


def fig_listings_per_model(df, out):
    counts = df["brand_model"].value_counts().values
    rank = np.arange(1, len(counts) + 1)
    few = counts < 10
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(rank[~few], counts[~few], color=BLUE, width=0.8)
    ax.bar(rank[few], counts[few], color=ORANGE, width=0.8)
    ax.set_yscale("log")
    ax.set(xlabel="Car models, ranked by number of listings", ylabel="Listings (log scale)", xlim=(0, len(counts) + 1))
    ax.grid(axis="x", visible=False)
    ax.annotate(f"Ford Fiesta: {counts[0]:,} listings", (rank[0], counts[0]), xytext=(12, -4),
                textcoords="offset points", color=INK, fontsize=9)
    ax.annotate(f"{few.sum()} models with fewer than 10 listings", (rank[few].mean(), 9),
                xytext=(len(counts), 400), color=INK, fontsize=9, ha="right",
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Figure 3: A few popular models dominate, with a long tail of rare ones",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    _, df, _ = build_dataset(raw_dir)
    out = Path("outputs"); out.mkdir(exist_ok=True)
    fig_price_distribution(df, out / "fig1_price_distribution.png")
    share = fig_depreciation(df, out / "fig2_depreciation_curves.png")
    fig_listings_per_model(df, out / "fig3_listings_per_model.png")
    share.round(1).to_csv(out / "depreciation_share_by_age.csv")
    print("Figures saved to", out.resolve())
