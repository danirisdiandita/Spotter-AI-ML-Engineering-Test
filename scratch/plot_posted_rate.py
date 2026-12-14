"""Exploratory plots of posted_rate against every feature in train-test.csv.

Usage: python scratch/plot_posted_rate.py [path/to/train-test.csv] [out_dir]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "train-test.csv")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "scratch/plots")
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
EQUIP_COLOR = {"Dry Van": "#257de0", "Reefer": "#f47230", "Flatbed": "#00b894"}
BLUE = "#257de0"
SEQ = mcolors.LinearSegmentedColormap.from_list(
    "seq", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = mcolors.LinearSegmentedColormap.from_list(
    "div", ["#0e3d7e", "#338ced", "#cce3fd", "#efefef", "#fbd0d0", "#ec4647", "#9b1c1d"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 140,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.titlesize": 14, "figure.titleweight": "bold",
})

df = pd.read_csv(SRC, parse_dates=["date"])
df["rate_per_mile"] = df.posted_rate / df.distance
df["log_rate"] = np.log10(df.posted_rate)
df["lane"] = df.pickup + " → " + df.delivery
df["dow"] = df.date.dt.day_name().str[:3]
df["month"] = df.date.dt.month
df["weight_missing"] = df.weight.isna()
df["market_missing"] = df.market_index.isna()
EQUIP = [e for e in EQUIP_COLOR if e in set(df.equipment)]

NUMERIC = ["distance", "weight", "market_index", "quote_signal",
           "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
TARGETS = {"posted_rate": "posted_rate ($)", "rate_per_mile": "rate per mile ($/mi)"}


def save(fig, name, title=None, sub=None):
    h = fig.get_figheight()
    top = max(ax.get_position().y1 for ax in fig.axes)
    if title:
        fig.text(0.01, top + 0.62 / h, title, ha="left", va="bottom", color=INK, fontsize=14, fontweight="bold")
    if sub:
        fig.text(0.01, top + 0.40 / h, sub, ha="left", va="bottom", color=INK2, fontsize=9.5)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def binned(x, y, bins=30):
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, bins + 1)))
    idx = np.digitize(x, edges[1:-1])
    g = pd.DataFrame({"x": x, "y": y, "b": idx}).dropna().groupby("b")
    return g.x.median(), g.y.median(), g.y.quantile(0.25), g.y.quantile(0.75)


def money(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# 01 target distribution
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
axs[0].hist(df.posted_rate, bins=120, color=BLUE, edgecolor="white", linewidth=0.3)
axs[0].set(xlabel="posted_rate ($)", ylabel="loads", title="posted_rate (raw)")
money(axs[0], "x")
for e in EQUIP:
    axs[1].hist(df.loc[df.equipment == e, "log_rate"], bins=100, histtype="step",
                linewidth=2, color=EQUIP_COLOR[e], label=e)
axs[1].set(xlabel="log10(posted_rate)", title="log10(posted_rate) by equipment")
axs[1].legend()
rpm = df.rate_per_mile.clip(upper=df.rate_per_mile.quantile(0.995))
for e in EQUIP:
    axs[2].hist(rpm[df.equipment == e], bins=100, histtype="step", linewidth=2,
                color=EQUIP_COLOR[e], label=e)
axs[2].set(xlabel="rate per mile ($/mi), clipped at p99.5", title="rate per mile by equipment")
axs[2].legend()
q = df.posted_rate.quantile([0.5, 0.99, 1]).round(0).tolist()
save(fig, "01_target_distribution.png", "What does posted_rate look like?",
     f"n={len(df):,}  median ${q[0]:,.0f}  p99 ${q[1]:,.0f}  max ${q[2]:,.0f}. Right-skewed; log and per-mile views make it readable.")

# 02 & 03 every numeric feature vs each target (hexbin density + binned median/IQR)
for i, (tgt, tlabel) in enumerate(TARGETS.items(), start=2):
    y = df[tgt]
    ylim = (y.quantile(0.002), y.quantile(0.995))
    fig, axs = plt.subplots(2, 4, figsize=(18, 9), gridspec_kw={"hspace": 0.38})
    for ax, col in zip(axs.flat, NUMERIC):
        m = df[col].notna()
        ax.hexbin(df.loc[m, col], y[m].clip(*ylim), gridsize=45, cmap=SEQ, mincnt=1,
                  bins="log", linewidths=0)
        bx, by, lo, hi = binned(df.loc[m, col], y[m])
        ax.fill_between(bx, lo, hi, color="#f47230", alpha=0.18, linewidth=0)
        ax.plot(bx, by, color="#f47230", linewidth=2, label="binned median (IQR band)")
        r = df.loc[m, [col, tgt]].corr(method="spearman").iloc[0, 1]
        ax.set(xlabel=col, ylabel=tlabel, ylim=ylim, title=f"{col}   ρ={r:+.2f}")
    axs.flat[0].legend(loc="upper left")
    save(fig, f"0{i}_numeric_vs_{tgt}.png", f"{tlabel} vs every numeric feature",
         "Hexbin = load density (log). Orange = median per quantile bin with IQR band. ρ = Spearman.")

# 04 distance vs posted_rate per equipment
fig, axs = plt.subplots(1, 2, figsize=(16, 6))
samp = df.sample(min(len(df), 15000), random_state=0)
for e in EQUIP:
    s = samp[samp.equipment == e]
    axs[0].scatter(s.distance, s.posted_rate, s=5, alpha=0.25, color=EQUIP_COLOR[e], linewidths=0)
    full = df[df.equipment == e]
    bx, by, _, _ = binned(full.distance, full.posted_rate, 40)
    axs[0].plot(bx, by, color=EQUIP_COLOR[e], linewidth=2.5, label=e)
    bx, by, lo, hi = binned(full.distance, full.rate_per_mile, 40)
    axs[1].fill_between(bx, lo, hi, color=EQUIP_COLOR[e], alpha=0.12, linewidth=0)
    axs[1].plot(bx, by, color=EQUIP_COLOR[e], linewidth=2.5, label=e)
axs[0].set(xlabel="distance (mi)", ylabel="posted_rate ($)", ylim=(0, df.posted_rate.quantile(0.995)),
           title="posted_rate vs distance (15k sample, median lines on full data)")
axs[1].set(xlabel="distance (mi)", ylabel="rate per mile ($/mi)", ylim=(0, df.rate_per_mile.quantile(0.99)),
           title="rate per mile vs distance: short hauls pay more per mile")
money(axs[0])
for ax in axs:
    ax.legend()
save(fig, "04_distance_by_equipment.png", "Distance is the dominant driver; equipment shifts the curve")

# 05 equipment (categorical)
fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for ax, tgt in zip(axs[:2], TARGETS):
    lo_q, hi_q = df[tgt].quantile([0.01, 0.99])
    data = [df.loc[(df.equipment == e) & df[tgt].between(lo_q, hi_q), tgt] for e in EQUIP]
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for body, e in zip(parts["bodies"], EQUIP):
        body.set_facecolor(EQUIP_COLOR[e]); body.set_alpha(0.35); body.set_edgecolor(EQUIP_COLOR[e])
    ax.boxplot(data, widths=0.15, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="white", color=INK2), medianprops=dict(color=INK, linewidth=2),
               whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    ax.set_xticks(range(1, len(EQUIP) + 1), EQUIP)
    ax.set(ylabel=TARGETS[tgt], title=f"{tgt} by equipment (p1 to p99)")
    for k, d in enumerate(data, start=1):
        ax.annotate(f"med {d.median():,.2f}" if tgt == "rate_per_mile" else f"med ${d.median():,.0f}",
                    (k, d.quantile(0.75)), xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", pad=1))
counts = df.equipment.value_counts().reindex(EQUIP)
axs[2].bar(EQUIP, counts, color=[EQUIP_COLOR[e] for e in EQUIP], width=0.6)
for k, v in enumerate(counts):
    axs[2].annotate(f"{v:,}", (k, v), xytext=(0, 3), textcoords="offset points", ha="center", color=INK)
axs[2].set(ylabel="loads", title="load count by equipment")
save(fig, "05_equipment.png", "Equipment type")

# 06 pickup & delivery city (categorical, 64 levels each)
fig, axs = plt.subplots(1, 2, figsize=(16, 15))
for ax, col in zip(axs, ["pickup", "delivery"]):
    g = df.groupby(col).rate_per_mile.agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75), "size"])
    g.columns = ["med", "q1", "q3", "n"]
    g = g.sort_values("med")
    ypos = np.arange(len(g))
    ax.hlines(ypos, g.q1, g.q3, color="#84b9f3", linewidth=4)
    ax.scatter(g.med, ypos, color="#0e3d7e", s=22, zorder=3)
    ax.set_yticks(ypos, [f"{c}  ({n:,})" for c, n in zip(g.index, g.n)], fontsize=8)
    ax.axvline(df.rate_per_mile.median(), color="#ec4647", linewidth=1, linestyle="--", label="overall median")
    ax.set(xlabel="rate per mile ($/mi)", title=f"{col} city: median and IQR rate per mile (n loads)")
    ax.set_ylim(-1, len(g)); ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
save(fig, "06_city_rate_per_mile.png", "Origin and destination cities",
     "Per-mile so long-haul cities don't dominate. Dot = median, bar = IQR.")

# 07 lane matrix: pickup x delivery median rate per mile, as deviation from overall
order = df.groupby("pickup").pickup_lon.first().sort_values().index
dorder = df.groupby("delivery").delivery_lon.first().sort_values().index
piv = df.pivot_table(index="pickup", columns="delivery", values="rate_per_mile", aggfunc="median").reindex(index=order, columns=dorder)
dev = piv / df.rate_per_mile.median() - 1
lim = np.nanquantile(np.abs(dev.values), 0.97)
fig, ax = plt.subplots(figsize=(17, 15))
im = ax.imshow(dev.values, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
ax.set_xticks(range(len(dorder)), dorder, rotation=90, fontsize=7)
ax.set_yticks(range(len(order)), order, fontsize=7)
ax.set(xlabel="delivery (west → east)", ylabel="pickup (west → east)")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, format=plt.FuncFormatter(lambda v, _: f"{v:+.0%}"))
cb.set_label("median $/mi vs overall median")
save(fig, "07_lane_matrix.png", "Lane matrix: median rate per mile per pickup → delivery",
     f"{df.lane.nunique():,} lanes seen. Blue = cheaper than typical, red = pricier. Blank = lane never observed.")

# 08 geography: city map coloured by median rate per mile as origin / destination
fig, axs = plt.subplots(1, 2, figsize=(17, 6.5))
for ax, side in zip(axs, ["pickup", "delivery"]):
    g = df.groupby(side).agg(lat=(f"{side}_lat", "first"), lon=(f"{side}_lon", "first"),
                             rpm=("rate_per_mile", "median"), n=("load_id", "size"))
    sc = ax.scatter(g.lon, g.lat, c=g.rpm, s=g.n / g.n.max() * 500 + 20, cmap=SEQ,
                    edgecolors="white", linewidths=1.5)
    for c, r in pd.concat([g.nlargest(3, "rpm"), g.nsmallest(3, "rpm")]).iterrows():
        ax.annotate(f"{c} {r.rpm:.2f}", (r.lon, r.lat), xytext=(-14 if r.lon > -95 else 10, 12),
                    textcoords="offset points", fontsize=8, color=INK, ha="right" if r.lon > -95 else "left",
                    arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01).set_label("median $/mi")
    ax.set(xlabel="longitude", ylabel="latitude", title=f"as {side} (size = loads; 3 highest and 3 lowest labelled)")
save(fig, "08_city_map.png", "Where loads start and end, and what they pay per mile")

# 09 time: daily trend, day of week, month, market_index over time
daily = df.groupby(["date", "equipment"]).rate_per_mile.median().unstack()
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
ax = fig.add_subplot(gs[0, :])
for e in EQUIP:
    ax.plot(daily.index, daily[e], color=EQUIP_COLOR[e], linewidth=0.8, alpha=0.35)
    ax.plot(daily.index, daily[e].rolling(7, center=True).mean(), color=EQUIP_COLOR[e], linewidth=2.2, label=f"{e} (7-day mean)")
ax.set(ylabel="daily median $/mi", title="rate per mile over time")
ax.legend(ncol=3, loc="upper left")
ax2 = fig.add_subplot(gs[1, 0])
dows = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
gd = df.groupby(["dow", "equipment"]).rate_per_mile.median().unstack().reindex(dows)
w = 0.26
for k, e in enumerate(EQUIP):
    ax2.bar(np.arange(7) + (k - 1) * w, gd[e], width=w - 0.03, color=EQUIP_COLOR[e], label=e)
ax2.set_xticks(range(7), dows)
ax2.set_ylim(gd.min().min() * 0.95, gd.max().max() * 1.02)
ax2.set(ylabel="median $/mi", title="day of week (axis not zero-based)")
ax3 = fig.add_subplot(gs[1, 1])
gm = df.groupby(["month", "equipment"]).rate_per_mile.median().unstack()
for e in EQUIP:
    ax3.plot(gm.index, gm[e], marker="o", markersize=7, color=EQUIP_COLOR[e], linewidth=2, label=e,
             markeredgecolor="white", markeredgewidth=1.5)
ax3.set_xticks(gm.index)
ax3.set(xlabel="month", ylabel="median $/mi", title="by month")
ax4 = fig.add_subplot(gs[1, 2])
dm = df.groupby("date").agg(mi=("market_index", "mean"), rpm=("rate_per_mile", "median"))
ax4.plot(dm.index, dm.mi, color="#6a4ce2", linewidth=1.5)
ax4.set(ylabel="mean market_index", title="market_index over time")
import matplotlib.dates as mdates
ax4.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=1, interval=2))
ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
save(fig, "09_time.png", "Seasonality and trend",
     f"{df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}, {df.date.nunique()} days.")

# 10 market_index and quote_signal: the two "market" features, per equipment, against rate per mile
fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, col in zip(axs[:2], ["market_index", "quote_signal"]):
    for e in EQUIP:
        s = df[(df.equipment == e) & df[col].notna()]
        bx, by, lo, hi = binned(s[col], s.rate_per_mile, 30)
        ax.fill_between(bx, lo, hi, color=EQUIP_COLOR[e], alpha=0.12, linewidth=0)
        ax.plot(bx, by, color=EQUIP_COLOR[e], linewidth=2.2, label=e)
    ax.set(xlabel=col, ylabel="rate per mile ($/mi)", title=f"rate per mile vs {col}")
    ax.legend()
s = df.dropna(subset=["market_index"]).sample(15000, random_state=1)
sc = axs[2].scatter(s.market_index, s.quote_signal, c=s.rate_per_mile.clip(upper=s.rate_per_mile.quantile(.99)),
                    s=4, cmap=SEQ, alpha=0.6, linewidths=0)
fig.colorbar(sc, ax=axs[2], fraction=0.04).set_label("$/mi")
axs[2].set(xlabel="market_index", ylabel="quote_signal", title="market_index vs quote_signal (colour = $/mi)")
save(fig, "10_market_signals.png", "Market signals vs rate per mile",
     "Median line with IQR band per equipment.")

# 11 weight per equipment
fig, axs = plt.subplots(1, 2, figsize=(16, 5.5))
for e in EQUIP:
    s = df[(df.equipment == e) & df.weight.notna()]
    axs[0].hist(s.weight, bins=80, histtype="step", linewidth=2, color=EQUIP_COLOR[e], label=e)
    bx, by, lo, hi = binned(s.weight, s.rate_per_mile, 25)
    axs[1].fill_between(bx, lo, hi, color=EQUIP_COLOR[e], alpha=0.12, linewidth=0)
    axs[1].plot(bx, by, color=EQUIP_COLOR[e], linewidth=2.2, label=e)
axs[0].set(xlabel="weight (lb)", ylabel="loads", title="weight distribution")
axs[1].set(xlabel="weight (lb)", ylabel="rate per mile ($/mi)", title="rate per mile vs weight")
for ax in axs:
    ax.legend()
save(fig, "11_weight.png", "Weight", f"{int((df.weight < 0).sum())} loads have negative weight (likely sign-flipped); {int(df.weight.isna().sum())} missing; {int((df.weight == df.weight.max()).sum())} sit exactly at the {df.weight.max():,.0f} lb max (a cap).")

# 12 missingness: does a missing value carry signal?
fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for ax, flag, name in [(axs[0], "weight_missing", "weight"), (axs[1], "market_missing", "market_index")]:
    data = [df.loc[~df[flag], "rate_per_mile"], df.loc[df[flag], "rate_per_mile"]]
    ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", color=INK2), medianprops=dict(color=INK, linewidth=2))
    ax.set_xticks([1, 2], [f"present\n(n={len(data[0]):,})", f"missing\n(n={len(data[1]):,})"])
    ax.set(ylabel="rate per mile ($/mi)", title=f"{name}: present vs missing")
mm = df.groupby("equipment")[["weight_missing", "market_missing"]].mean().reindex(EQUIP) * 100
x = np.arange(len(EQUIP))
axs[2].bar(x - 0.18, mm.weight_missing, 0.34, color="#257de0", label="weight missing")
axs[2].bar(x + 0.18, mm.market_missing, 0.34, color="#f47230", label="market_index missing")
axs[2].set_xticks(x, EQUIP)
axs[2].set(ylabel="% of loads", title="missing rate by equipment", ylim=(0, mm.values.max() * 1.35))
axs[2].legend(loc="upper left", ncol=2)
save(fig, "12_missingness.png", "Missing values")

# 13 anomalies: posted_rate relative to what distance + equipment predict
dbin = pd.qcut(df.distance, 40)
df["rate_ratio"] = df.rate_per_mile / df.groupby([dbin, "equipment"], observed=True).rate_per_mile.transform("median")
band = pd.cut(df.rate_ratio, [0, 0.65, 1.6, np.inf], labels=["low (<0.65×)", "normal", "high (>1.6×)"])
BAND_COLOR = {"low (<0.65×)": "#257de0", "normal": "#c2c2c2", "high (>1.6×)": "#ec4647"}
fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
axs[0].hist(np.log2(df.rate_ratio), bins=160, color=INK2, edgecolor="none")
axs[0].set_yscale("log")
axs[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{2**v:g}×"))
axs[0].set(xlabel=r"\$/mi ÷ median \$/mi for same distance bin & equipment (log2)", ylabel="loads (log)",
           title="rate ratio: three separated clusters")
s = pd.concat([df[band == "normal"].sample(12000, random_state=2), df[band != "normal"]])
for b, c in BAND_COLOR.items():
    t = s[band.loc[s.index] == b]
    axs[1].scatter(t.distance, t.posted_rate, s=4 if b == "normal" else 10, color=c, linewidths=0,
                   label=f"{b}  n={int((band == b).sum()):,}")
axs[1].set(xlabel="distance (mi)", ylabel="posted_rate ($)", title="anomalies vs distance")
money(axs[1]); axs[1].legend(loc="upper left")
share = pd.crosstab(band, df.equipment, normalize="index").reindex(columns=EQUIP) * 100
x = np.arange(len(EQUIP)); w = 0.27
for k, b in enumerate(BAND_COLOR):
    axs[2].bar(x + (k - 1) * w, share.loc[b], w - 0.03, color=BAND_COLOR[b], label=b)
axs[2].set_xticks(x, EQUIP)
axs[2].set(ylabel="% of band", title="equipment mix per band")
axs[2].legend()
save(fig, "13_anomalies.png", "The tail is not a tail: posted_rate has discrete anomaly bands",
     "Empty gap between 0.5× and 0.8×, and between 1.25× and 2×. These look like data errors or a separate pricing regime, not noise.")

# 14 correlation matrix of numeric features + targets
cols = ["posted_rate", "rate_per_mile", "log_rate"] + NUMERIC + ["month"]
c = df[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
ax.set_yticks(range(len(cols)), cols)
ax.grid(False)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = c.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 else INK)
fig.colorbar(im, ax=ax, fraction=0.04).set_label("Spearman ρ")
save(fig, "14_correlation.png", "Spearman correlation between numeric features and targets")

# 15 top / bottom lanes with enough volume
lg = df.groupby(["lane", "equipment"]).rate_per_mile.agg(["median", "size"]).reset_index()
lg = lg[lg["size"] >= 30].sort_values("median")
pick = pd.concat([lg.head(15), lg.tail(15)])
fig, ax = plt.subplots(figsize=(12, 10))
ypos = np.arange(len(pick))
ax.barh(ypos, pick["median"], color=[EQUIP_COLOR[e] for e in pick.equipment], height=0.7)
ax.set_yticks(ypos, [f"{l} · {e} (n={n})" for l, e, n in zip(pick.lane, pick.equipment, pick["size"])], fontsize=8)
ax.axhline(14.5, color=INK2, linewidth=1, linestyle=":")
ax.set(xlabel="median rate per mile ($/mi)")
ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=EQUIP_COLOR[e]) for e in EQUIP], labels=EQUIP, loc="lower right")
save(fig, "15_extreme_lanes.png", "Cheapest and priciest lane × equipment combos (≥30 loads)")
