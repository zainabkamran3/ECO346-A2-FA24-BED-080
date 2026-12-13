# ECO346 Assignment 2: FA24-BED-080

**Language:** Python (pandas, numpy, matplotlib, scipy). Data are read straight from the course repository.

**My countries:** Saudi Arabia (SAU, focus), Honduras (HND), Netherlands (NLD), Thailand (THA), Poland (POL), plus Pakistan (PAK) as benchmark.

**Run order:** `code/01_ranking.py`, `code/02_indicators.py`, `code/03_one_country.py`, `code/04_trajectories.py`. Each saves its figures (SVG) to `figures/`.

**Checks:** cross-section = 137 countries; panel = 141 countries.

---

## Question 1: Ranking three ways

![Figure 1](figures/fig1_slopegraph.svg)

World ranks out of 137 (1 = highest):

| Country | I1 | I2 | I3 |
|---|---|---|---|
| **Saudi Arabia** | **15** | **15** | **30** |
| Honduras | 107 | 107 | 111 |
| Netherlands | 9 | 9 | 6 |
| Thailand | 71 | 72 | 64 |
| Poland | 33 | 32 | 33 |
| Pakistan | 116 | 117 | 128 |

**Written answer:**
_[Write here]_

---

## Question 2: How the indicators move together

![Figure 2a](figures/fig2a_heatmap.svg)
![Figure 2b](figures/fig2b_profiles.svg)

Least correlated indicator: **women's labour force participation (lfp_female)**. Its mean absolute Spearman correlation with the other seven is 0.04; the next lowest is urban population at 0.56.

**Written answer:**
_[Write here]_

---

## Question 3: One country, four views (Saudi Arabia)

![Figure 3](figures/fig3_saudi_four_views.svg)

- Base year: **1950**
- Average annual growth rate of GDP per capita, 1950 to 2022: **3.77%**

**Written answer:**
_[Write here]_

---

## Question 4: Among the world's trajectories

![Figure 4a](figures/fig4a_world_trajectories.svg)
![Figure 4b](figures/fig4b_event_time.svg)
![Figure 4c](figures/fig4c_sigma_convergence.svg)

- Doubling year of Saudi Arabia: **1963**
- Doubling years of the others: Honduras 2006, Netherlands 1971, Thailand 1969, Poland 1972, Pakistan 1983
- Standard deviation of log GDP per capita across my six countries: **0.82 in 1950, 1.05 in 2022** (sample standard deviation, n - 1)
- All 141 countries: 0.94 in 1950, 1.27 in 2022

**Written answer:**
_[Write here]_
