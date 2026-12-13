# Question 2: Spearman heatmap (Fig 2a) and country profiles (Fig 2b).

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

LOCAL = os.environ.get("LOCAL_DATA", "")
URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
wdi = pd.read_csv((LOCAL or URL) + "wdi_multi.csv")

mine = ["SAU", "HND", "NLD", "THA", "POL", "PAK"]
names = {"SAU": "Saudi Arabia", "HND": "Honduras", "NLD": "Netherlands",
         "THA": "Thailand", "POL": "Poland", "PAK": "Pakistan"}

# 1. same cross-section as Question 1 (137 countries)
ind = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet",
       "lfp_female", "fertility", "urban"]
x = wdi[(wdi["year"] >= 2019) & (wdi["year"] <= 2024)].sort_values(["iso3", "year"])
cs = x.groupby("iso3")[ind].last().dropna()
cs["gdppc_ppp"] = np.log(cs["gdppc_ppp"])            # GDP per capita in logs
cs = cs.rename(columns={"gdppc_ppp": "ln_gdppc"})

# 2. Spearman rank correlations (8 x 8)
rho = cs.corr(method="spearman")

# 3. reorder so indicators that move together are next to each other:
#    hierarchical clustering on the distance 1 - rho
dist = squareform(1 - rho.values, checks=False)
order = leaves_list(linkage(dist, method="average"))
rho_o = rho.iloc[order, order]
print(rho_o.round(2).to_string())

# 4. which indicator is least correlated with the others?
#    mean absolute correlation with the other seven
mac = (rho.abs().sum() - 1) / (len(rho) - 1)
print("\nMean |rho| with the other seven indicators:")
print(mac.sort_values().round(3).to_string())
print("Least correlated:", mac.idxmin())

os.makedirs("figures", exist_ok=True)
rho_o.round(3).to_csv("figures/q2_spearman.csv")

# 5. Figure 2a: heatmap, diverging palette centred on zero
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(rho_o.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(8)); ax.set_xticklabels(rho_o.columns, rotation=45, ha="right")
ax.set_yticks(range(8)); ax.set_yticklabels(rho_o.index)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{rho_o.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="Spearman rank correlation")
ax.set_title("Income, health, schooling and internet move together; "
             "women's labour force participation does not", loc="left", fontsize=10,
             fontweight="bold", wrap=True)
fig.text(0.01, 0.01, "Source: World Bank WDI, latest value 2019-2024, 137 countries. "
         "GDP per capita (PPP) in logs.", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figures/fig2a_heatmap.svg")

# 6. goalpost scores for Figure 2b (same goalposts as Question 1)
def score(v, lo, hi):
    return ((v - lo) / (hi - lo)).clip(0, 1)
raw = x.groupby("iso3")[ind].last().dropna()
s = pd.DataFrame({
    "GDP (log)": score(np.log(raw["gdppc_ppp"]), np.log(100), np.log(75000)),
    "Life exp.": score(raw["life_exp"], 20, 85),
    "U5 mortality\n(reversed)": score(raw["u5mr"], 200, 0),
    "Tertiary": score(raw["ter_gross"], 0, 100),
    "Internet": score(raw["internet"], 0, 100),
    "Women's LFP": score(raw["lfp_female"], 0, 100)})
print("\nProfiles (scores 0-1):")
print(s.loc[mine].round(2).rename(index=names).to_string())
s.loc[mine].round(3).to_csv("figures/q2_profiles.csv")

# 7. Figure 2b: small multiples, one panel per country
fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
for ax, c in zip(axes.ravel(), mine):
    ax.barh(range(6), s.loc[c].values, color="#d62728" if c == "SAU" else "#4c72b0")
    ax.set_title(names[c], fontsize=10, fontweight="bold" if c == "SAU" else None)
    ax.set_xlim(0, 1)
    ax.set_yticks(range(6)); ax.set_yticklabels(s.columns, fontsize=8)
    ax.invert_yaxis()
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
fig.suptitle("Women's participation is the weak spot in Saudi Arabia's profile; "
             "Pakistan trails on every score", x=0.01, ha="left", fontsize=11,
             fontweight="bold")
fig.text(0.01, 0.01, "Source: World Bank WDI, latest value 2019-2024. Scores use the "
         "Question 1 goalposts (0 = worst, 1 = best).", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig("figures/fig2b_profiles.svg")
