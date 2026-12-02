# Which stocks explain an anonymous product’s minute returns?

A stock can track a product closely because both move with the same theme. Once theme prices are available, a different stock may tell us more. This project ranks 4,983 stocks by both measures using minute quotes from January 4 to July 30, 2024. The primary ranking measures each stock’s standalone explanatory power. A second ranking measures how much it adds to a model that already observes 429 tag returns.

Only **five stocks appeared in both top-30 lists**. The June–July holdout also changed the interpretation of the rankings. Of the 30 standalone leaders, 26 reduced error in all four validation windows, but only one reduced error over the final holdout.

## How the ranking works

The notebook reads 170.8 million stock quote rows in Parquet batches and builds disk-backed price and return matrices. It aligns quotes on exact timestamps and computes log returns from consecutive, same-day minutes with two positive, finite prices. Identical quotes at the same timestamp are deduplicated. Conflicting quotes are marked missing. An unchanged price gives a zero return.

For each stock, four models estimate the product’s return **in the same minute**.

| Model | Information available |
|---|---|
| A | Mean target return over the training window |
| B | One stock’s return, fitted by OLS with an intercept |
| C | Eligible tag returns, fitted jointly by ridge regression |
| D | The same tags plus one stock, with all coefficients refitted by ridge regression |

The scores sum squared errors over four validation windows before dividing by the same baseline error.

$$
S_i^{\mathrm{total}}=\frac{\sum_f(\mathrm{SSE}_{A,f}-\mathrm{SSE}_{B_i,f})}{\sum_f\mathrm{SSE}_{A,f}},
\qquad
S_i^{\mathrm{incremental}}=\frac{\sum_f(\mathrm{SSE}_{C,f}-\mathrm{SSE}_{D_i,f})}{\sum_f\mathrm{SSE}_{A,f}}.
$$

Trading days are split chronologically. The first 40% train the initial models. The next four windows, each about 10% of days, use expanding training histories. Rankings are frozen before the final 20% holdout. Stocks need at least 80% coverage in each training and validation window. At evaluation time, a missing stock quote that prevents computing a return gives zero incremental improvement over the relevant baseline.

Tag standardization and mean imputation use training data. The ridge penalty is fixed at 0.1 under mean squared loss. A Cholesky factorization of the shared tag matrix is reused for each stock through a Schur complement. A numerical check in the notebook compares this calculation with a direct joint fit.

## Results

| Ranking | Development leader | Leader’s validation score | Leader’s holdout score | Positive holdout scores among top 30 | Median holdout score among top 30 |
|---|---|---:|---:|---:|---:|
| Standalone | 002414.SZ | +0.523% | −0.233% | 1/30 | −0.1649% |
| Incremental to tags | 300617.SZ | +0.119% | +0.124% | 9/30 | −0.0145% |

The holdout covers June 21 through July 30 (5,376 matched minutes). The tag-only model scored −0.4823% against the historical mean. Adding 300617.SZ recovered 0.124 percentage points, leaving the joint model roughly 0.358% behind the mean baseline on the same error scale.

Two limitations matter for interpreting “influence.” First, the models use contemporaneous returns, so the scores measure price co-movement. Establishing lead–lag effects would require lagged inputs. Second, only 26,304 of 30,413 valid target minutes overlap with stock returns. The excluded minutes account for 29.96% of the target’s sum of squared returns. The reported rankings apply to the overlapping trading hours.

## Run locally

Open the saved notebook to inspect both complete top-30 tables. To reproduce them, place these four inputs beside the notebook or set `DATA_DIR` in the first code cell.

| Input | Fields or structure |
|---|---|
| `stocks.parquet` | `time` (stored as `exchangeTime` in this sample), `Instrument`, `last` |
| `tag.parquet` | `time`, `sym`, `close` |
| `target.parquet` | `time`, `last` |
| `map.pic` | Pickled dictionary mapping each stock code to a list of tag codes |

From the directory containing the notebook, install the dependencies in your Python environment and launch JupyterLab.

```bash
python -m pip install jupyterlab numpy pandas pyarrow scipy threadpoolctl
python -m jupyterlab Q2.ipynb
```

Run the cells in order. The sample requires approximately 1.28 GiB of temporary disk space for the matrices. Set `TEMP_DIR` to choose another drive. The notebook writes `top30_total.csv`, `top30_incremental.csv`, and `all_stocks.csv` to `dual_ranking_results/`. CSV scores are fractions, so a value of 0.005 represents a 0.5% error reduction relative to the normalization baseline.
