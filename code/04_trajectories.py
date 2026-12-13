# Question 4: my six countries among the world's trajectories.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LOCAL = os.environ.get("LOCAL_DATA", "")
URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
mpd = pd.read_csv((LOCAL or URL) + "mpd2023.csv")

mine = ["SAU", "HND", "NLD", "THA", "POL", "PAK"]
names = {"SAU": "Saudi Arabia", "HND": "Honduras", "NLD": "Netherlands",
         "THA": "Thailand", "POL": "Poland", "PAK": "Pakistan"}
cols = {"SAU": "#d62728", "HND": "#8c564b", "NLD": "#1f77b4",
        "THA": "#2ca02c", "POL": "#ff7f0e", "PAK": "#7f7f7f"}

# 1. panel: 1950-2022, countries with gdppc in all 73 years, minus RUS, SUN, CSK, YUG
m = mpd[(mpd["year"] >= 1950) & (mpd["year"] <= 2022)]
n_years = m.dropna(subset=["gdppc"]).groupby("countrycode")["year"].nunique()
keep = [c for c in n_years[n_years == 73].index if c not in ["RUS", "SUN", "CSK", "YUG"]]
print("Countries in panel:", len(keep))              # should be 141
p = m[m["countrycode"].isin(keep)].pivot(index="year", columns="countrycode", values="gdppc")

# 2. Figure 4a: all countries as grey lines, my six in colour, labelled at the right
fig, ax = plt.subplots(figsize=(10, 6.5))
ax.plot(p.index, p.drop(columns=mine).values, color="lightgrey", linewidth=0.6)
# labels at the right-hand end; spread them apart so that they do not overlap
end = np.log10(p.loc[2022, mine]).sort_values()
pos = end.copy()
for i in range(1, len(pos)):                      # keep at least 0.07 (log10 units) between labels
    if pos.iloc[i] - pos.iloc[i - 1] < 0.07:
        pos.iloc[i] = pos.iloc[i - 1] + 0.07
for c in mine:
    ax.plot(p.index, p[c], color=cols[c], linewidth=2)
    ax.text(2023, 10 ** pos[c], names[c], color=cols[c], va="center", fontsize=9)
ax.set_yscale("log")
ax.set_xlim(1950, 2038)
ax.set_xlabel("Year")
ax.set_ylabel("GDP per capita (2011 int. $, log scale)")
ax.set_title("Saudi Arabia rose from 38th to 9th richest of 141 countries since 1950; "
             "Pakistan and Honduras stayed below the median", loc="left", fontsize=10,
             fontweight="bold")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Source: Maddison Project Database 2023. 141 countries with GDP per "
         "capita in every year 1950-2022 (RUS, SUN, CSK, YUG dropped).", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig4a_world_trajectories.svg")

# 3. Figure 4b: event time around the doubling year
fig, ax = plt.subplots(figsize=(9, 6))
doubling = {}
for c in mine:
    y = p[c]
    d = int(y[y >= 2 * y[1950]].index[0])             # first year at least twice the 1950 value
    doubling[c] = d
    t = np.arange(-10, 26)
    years = d + t
    ok = (years >= 1950) & (years <= 2022)            # keep only years we have
    idx = 100 * y.loc[years[ok]].values / y[d]
    ax.plot(t[ok], idx, color=cols[c], linewidth=2 if c == "SAU" else 1.5)
    ax.text(t[ok][-1] + 0.4, idx[-1], f"{names[c]} ({d})", color=cols[c], va="center", fontsize=8)
ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
ax.axhline(100, color="grey", linewidth=0.8, linestyle="--")
ax.set_xlim(-10, 33)
ax.set_xlabel("Years since the doubling year (t = 0)")
ax.set_ylabel("GDP per capita index (100 at t = 0)")
ax.set_title("Saudi Arabia doubled its 1950 income in 13 years, Pakistan took 33 "
             "and Honduras 56", loc="left", fontsize=10,
             fontweight="bold")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Source: Maddison Project Database 2023. Doubling year = first year GDP per "
         "capita is at least twice its 1950 value (in brackets). Series end in 2022.", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figures/fig4b_event_time.svg")
print("\nDoubling years:", {names[c]: d for c, d in doubling.items()})

# 4. Figure 4c: sigma convergence = standard deviation of log GDP per capita across countries
lp = np.log(p)
sd_six = lp[mine].std(axis=1, ddof=1)      # sample standard deviation (n - 1)
sd_world = lp.std(axis=1, ddof=1)
print("SD of log GDP per capita, six countries: 1950 =", round(sd_six[1950], 2),
      " 2022 =", round(sd_six[2022], 2))
print("SD of log GDP per capita, 141 countries: 1950 =", round(sd_world[1950], 2),
      " 2022 =", round(sd_world[2022], 2))
print("(with n instead of n - 1, six countries:",
      round(lp[mine].std(axis=1, ddof=0)[1950], 2), "and",
      round(lp[mine].std(axis=1, ddof=0)[2022], 2), ")")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(sd_six.index, sd_six.values, color="#d62728", linewidth=2, label="My six countries")
ax.plot(sd_world.index, sd_world.values, color="grey", linewidth=2, label="All 141 countries")
ax.set_ylim(0, 1.5)
ax.set_xlabel("Year")
ax.set_ylabel("Standard deviation of log GDP per capita")
ax.legend(frameon=False)
ax.set_title("Incomes diverged among my six countries and among the world's 141 since 1950",
             loc="left", fontsize=10, fontweight="bold")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Source: Maddison Project Database 2023. Sample standard deviation "
         "(n - 1) of ln GDP per capita in each year.", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figures/fig4c_sigma_convergence.svg")
