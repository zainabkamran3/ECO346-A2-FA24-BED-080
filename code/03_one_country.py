# Question 3: GDP per capita of Saudi Arabia, 1950-2022, four views.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LOCAL = os.environ.get("LOCAL_DATA", "")
URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
mpd = pd.read_csv((LOCAL or URL) + "mpd2023.csv")

# Hodrick-Prescott trend: the trend t minimises sum (y - t)^2 + lambda * sum (second difference of t)^2,
# which has the closed form  t = (I + lambda * K'K)^-1 y,  K = second-difference matrix.
def hp_trend(series, lamb=100):
    y = np.asarray(series, dtype=float)
    n = len(y)
    K = np.zeros((n - 2, n))
    for i in range(n - 2):
        K[i, i:i + 3] = [1, -2, 1]
    return np.linalg.solve(np.eye(n) + lamb * K.T @ K, y)

BASE_YEAR = 1950          # my choice; change it to see how the index panel changes

# 1. Saudi Arabia, 1950-2022
s = mpd[(mpd["countrycode"] == "SAU") & (mpd["year"] >= 1950) & (mpd["year"] <= 2022)]
y = s.set_index("year")["gdppc"]
print("Years:", len(y), " missing:", int(y.isna().sum()))

# 2. numbers to report
growth = 100 * (np.log(y[2022]) - np.log(y[1950])) / 72
print("Base year:", BASE_YEAR)
print("Average annual growth 1950-2022:", round(growth, 2), "%")

# 3. panel (c): index, 100 in the base year
index = 100 * y / y[BASE_YEAR]

# 4. panel (d): log GDP per capita, centred 5-year moving average, HP trend (lambda = 100)
ly = np.log(y)
ma = ly.rolling(window=5, center=True).mean()     # first 2 and last 2 years are missing
trend = pd.Series(hp_trend(ly, lamb=100), index=ly.index)
print("\nLast years: log GDP, 5-yr MA, HP trend")
print(pd.DataFrame({"log_gdp": ly, "ma5": ma, "hp": trend}).loc[2016:2022].round(3).to_string())

# 5. the figure: four panels
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
a, b, c, d = ax.ravel()
a.plot(y.index, y.values, color="#d62728")
a.set_title("(a) Level, linear axis", loc="left", fontsize=10, fontweight="bold")
a.set_ylabel("GDP per capita (2011 int. $)")

b.plot(y.index, y.values, color="#d62728")
b.set_yscale("log")
b.set_title("(b) Level, log axis", loc="left", fontsize=10, fontweight="bold")
b.set_ylabel("GDP per capita (log scale)")

c.plot(index.index, index.values, color="#d62728")
c.axhline(100, color="grey", linewidth=0.8, linestyle="--")
c.set_title(f"(c) Index, {BASE_YEAR} = 100", loc="left", fontsize=10, fontweight="bold")
c.set_ylabel(f"Index ({BASE_YEAR} = 100)")

d.plot(ly.index, ly.values, color="lightgrey", linewidth=2, label="Log GDP per capita")
d.plot(ma.index, ma.values, color="#1f77b4", label="Centred 5-year moving average")
d.plot(trend.index, trend.values, color="#d62728", linestyle="--", label="HP trend (lambda = 100)")
d.legend(frameon=False, fontsize=8, loc="upper left")
d.set_title("(d) Log level, moving average and HP trend", loc="left", fontsize=10,
            fontweight="bold")
d.set_ylabel("ln(GDP per capita)")

for p in (a, b, c, d):
    p.set_xlabel("Year")
    for sp in ["top", "right"]:
        p.spines[sp].set_visible(False)
fig.suptitle(f"Saudi Arabia's income grew about {growth:.2f}% a year since 1950, "
             f"in booms and busts rather than a steady climb", x=0.01, ha="left",
             fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "Source: Maddison Project Database 2023 (mpd2023), GDP per capita "
         "in 2011 international dollars.", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig3_saudi_four_views.svg")
