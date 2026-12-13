# Question 1: three indices, world ranks, slopegraph.
# My six countries: Saudi Arabia (focus), Honduras, Netherlands, Thailand, Poland + Pakistan.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Data are read straight from the course repository (rule 2).
# LOCAL is only used while testing; leave it empty when you run it yourself.
LOCAL = os.environ.get("LOCAL_DATA", "")
URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
wdi = pd.read_csv((LOCAL or URL) + "wdi_multi.csv")

mine = ["SAU", "HND", "NLD", "THA", "POL", "PAK"]
names = {"SAU": "Saudi Arabia", "HND": "Honduras", "NLD": "Netherlands",
         "THA": "Thailand", "POL": "Poland", "PAK": "Pakistan"}

# 1. cross-section: latest non-missing value in 2019-2024, per country and indicator
ind = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet",
       "lfp_female", "fertility", "urban"]
x = wdi[(wdi["year"] >= 2019) & (wdi["year"] <= 2024)].sort_values(["iso3", "year"])
cs = x.groupby("iso3")[ind].last().dropna()      # last() skips missing values
print("Countries in cross-section:", len(cs))     # should be 137

# 2. goalpost scores, cut at 0 and 1
def score(v, lo, hi):
    return ((v - lo) / (hi - lo)).clip(0, 1)

s = pd.DataFrame(index=cs.index)
s["gdp"]  = score(np.log(cs["gdppc_ppp"]), np.log(100), np.log(75000))
s["life"] = score(cs["life_exp"], 20, 85)
s["u5mr"] = score(cs["u5mr"], 200, 0)             # reversed: 200 -> 0, 0 -> 1
s["ter"]  = score(cs["ter_gross"], 0, 100)
s["net"]  = score(cs["internet"], 0, 100)
s["lfpf"] = score(cs["lfp_female"], 0, 100)
five = ["gdp", "life", "u5mr", "ter", "net"]

# 3. indices
idx = pd.DataFrame(index=cs.index)
idx["I1"] = s[five].mean(axis=1)                                   # arithmetic, 5 scores
idx["I2"] = np.exp(np.log(s[five].replace(0, np.nan)).mean(axis=1))  # geometric, 5 scores
idx["I2"] = idx["I2"].fillna(0)               # a zero score makes the geometric mean 0
idx["I3"] = s[five + ["lfpf"]].mean(axis=1)                        # arithmetic, 6 scores

# 4. ranks, 1 = highest ("min" gives tied countries the same, best rank)
ranks = idx.rank(ascending=False, method="min").astype(int)
print("Ties in I2 (zero scores):", int((idx["I2"] == 0).sum()))

out = ranks.loc[mine].copy()
out.insert(0, "country", [names[c] for c in out.index])
print(out.to_string())
print("\nFocus country, Saudi Arabia:", ranks.loc["SAU"].to_dict())
os.makedirs("figures", exist_ok=True)
s.round(4).to_csv("figures/q1_scores.csv")
idx.round(4).to_csv("figures/q1_indices.csv")
ranks.loc[mine].to_csv("figures/q1_ranks_my_countries.csv")

# 5. Figure 1: slopegraph of the six ranks under I1, I2, I3
fig, ax = plt.subplots(figsize=(9, 6))
cols = {"SAU": "#d62728", "HND": "#8c564b", "NLD": "#1f77b4",
        "THA": "#2ca02c", "POL": "#ff7f0e", "PAK": "#7f7f7f"}
xs = [0, 1, 2]
for c in mine:
    y = ranks.loc[c, ["I1", "I2", "I3"]].values
    ax.plot(xs, y, "-o", color=cols[c], linewidth=2.5 if c == "SAU" else 1.5, markersize=6)
    ax.text(-0.06, y[0], f"{names[c]} {y[0]}", ha="right", va="center", color=cols[c])
    ax.text(2.06, y[2], f"{y[2]} {names[c]}", ha="left", va="center", color=cols[c])
ax.set_xlim(-0.9, 2.9)
ax.invert_yaxis()
ax.set_xticks(xs)
ax.set_xticklabels(["I1\narithmetic, 5 scores", "I2\ngeometric, 5 scores",
                    "I3\narithmetic, 6 scores"])
ax.set_ylabel("World rank among 137 countries (1 = highest)")
ax.set_title("Changing the index moves countries' ranks; the six keep their broad order",
             loc="left", fontsize=11, fontweight="bold")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Source: World Bank WDI, latest value 2019-2024. Goalpost scores; "
         "GDP per capita (PPP) scored in logs; under-5 mortality reversed.", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figures/fig1_slopegraph.svg")
