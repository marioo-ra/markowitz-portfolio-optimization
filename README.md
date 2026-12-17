# Markowitz Portfolio Optimization

Efficient frontier for 15 US-listed assets, using Monte Carlo simulation and numerical optimization in Python, with out-of-sample validation.

- **Train:** 2015-2022 (2,014 days), used for every estimate and decision.
- **Test:** 2023-2025 (752 days), used only to evaluate the final weights.
- **Assets:** AAPL, AMD, AMZN, BABA, GLD, GOOGL, INTC, JNJ, META, MSFT, NFLX, NVDA, TLT, TSLA, XOM.

## Theory

Markowitz (1952): an asset should be judged by what it adds to a portfolio, both in return and in risk. Diversification lowers risk when assets do not move perfectly together.

### Building blocks

Daily simple return of asset $i$ on day $t$, from its price $P$:

$$r_{t,i} = \frac{P_{t,i}}{P_{t-1,i}} - 1$$

| Symbol | Size | Meaning | In the code |
|---|---|---|---|
| $w$ | 15 | Weights: fraction of capital in each asset. $\sum_i w_i = 1$, $w_i \ge 0$ (no short selling) | `weights` |
| $\mu$ | 15 | Annualized mean return of each asset: $\mu_i = 252 \cdot \bar r_i$ | `mu` |
| $\Sigma$ | 15 × 15 | Annualized covariance matrix: 252 × daily covariances | `cov` |
| $\sigma$ | 15 | Volatility of each asset: $\sigma_i = \sqrt{\Sigma_{ii}}$ | `vol` |
| $\rho$ | 15 × 15 | Correlations: $\rho_{ij} = \Sigma_{ij} / (\sigma_i \sigma_j)$ | `corr` |

### The products

**Portfolio return** (a number): weighted average of the asset returns.

$$\mu_p = w^\top \mu = \sum_i w_i \mu_i$$

**$\Sigma w$** (a vector of 15): covariance of each asset with the whole portfolio.

**Portfolio variance and volatility** (numbers):

$$\sigma_p^2 = w^\top \Sigma w = \sum_i \sum_j w_i w_j \Sigma_{ij} \qquad \sigma_p = \sqrt{w^\top \Sigma w}$$

Note that $\sigma_p$ is **not** $w^\top \sigma$. It is always lower than or equal to it.

**Sharpe ratio:** excess return over the risk-free rate $r_f$ per unit of risk.

$$S = \frac{\mu_p - r_f}{\sigma_p}$$

### Many portfolios at once

| Operation | Sizes | Result |
|---|---|---|
| `W @ mu` | (100,000 × 15) · (15) | Return of each random portfolio |
| `einsum("ij,jk,ik->i", W, cov, W)` | (100,000 × 15), (15 × 15), (100,000 × 15) | Variance of each random portfolio |
| `returns @ weights` | (752 × 15) · (15 × 3) | Daily returns of the 3 test portfolios |

### Efficient frontier

For each target return $R^*$, the portfolio with the lowest risk:

$$\min_w \; w^\top \Sigma w \quad \text{subject to} \quad w^\top \mu = R^*, \; \sum_i w_i = 1, \; w_i \ge 0$$

It is solved with SciPy (SLSQP). Monte Carlo (Dirichlet weights) only **explores**: random portfolios rarely concentrate, so they do not reach the whole frontier.

## Project structure

| Step | Script | Does |
|---|---|---|
| 1 | `data.py` | Downloads adjusted prices and splits train/test |
| 2 | `stats.py` | Estimates $\mu$, $\Sigma$ and correlations |
| 3 | `montecarlo.py` | Simulates 100,000 portfolios |
| 4 | `frontier.py` | Computes the frontier and optimal portfolios |
| 5 | `validate.py` | Evaluates them on test data |

`portfolio.py` is the shared module with the portfolio metrics; run it on its own to check them.

## How to run

Requires Python 3.11 or later.

```bash
pip install -r requirements.txt
python data.py
python stats.py
python montecarlo.py
python frontier.py
python validate.py
```

Figures and CSV files are written to `data/`. Yahoo Finance may revise historical prices, so results can differ slightly.

## Results

### Train (2015-2022, risk-free rate 1%)

| Portfolio | Return | Volatility | Sharpe |
|---|---|---|---|
| Max Sharpe (SciPy) | 25.7% | 19.6% | 1.26 |
| Min volatility (SciPy) | 5.9% | 8.9% | 0.55 |
| Equal weight | 22.5% | 22.1% | 0.97 |

Max Sharpe weights: GLD 32.5%, NVDA 20.2%, JNJ 17.0%, AMD 9.3%, TSLA 5.8%, MSFT 5.7%, TLT 4.8%, NFLX 4.5%.

![Efficient frontier](docs/efficient_frontier.png)

**Reading the frontier**

- The curve starts at the minimum volatility portfolio and ends at 100% AMD, the asset with the highest mean return (no short selling or leverage).
- The random portfolios stay well inside it: with 15 assets, random weights are rarely concentrated.
- The max Sharpe portfolio reaches 1.26, against 1.20 for the best of 100,000 simulations.
- Above roughly 45% volatility the curve flattens: much more risk buys little extra return.

![Correlations](docs/correlation.png)

**Reading the correlations**

- Large technology stocks move together (MSFT, GOOGL, AAPL, AMZN), so holding all of them diversifies less than it seems.
- GLD is close to zero against the stocks, and TLT is slightly negative. This is why they appear in the low-risk portfolios even with low returns.

### Test (2023-2025, risk-free rate 4.7%)

| Portfolio | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Max Sharpe | 52.2% | 17.9% | 2.18 | -14.1% |
| Equal weight | 43.5% | 19.3% | 1.72 | -20.2% |
| SPY | 23.2% | 15.4% | 1.13 | -18.8% |
| Min volatility | 12.5% | 9.7% | 0.78 | -11.2% |

![Out-of-sample performance](docs/test_performance.png)

**Analysis of the test**

- **Until early 2024**, max Sharpe and equal weight move almost together. The gap opens afterwards.
- **Max Sharpe** ends first: 1 USD becomes about 3.50, against 2.93 (equal weight), 1.87 (SPY) and 1.42 (min volatility). It also had a smaller drawdown than equal weight and SPY.
- **April 2025:** the tariff sell-off is visible as a sharp drop in max Sharpe, equal weight and SPY. Min volatility barely moves.
- **Min volatility** did what it was built for (lowest volatility and drawdown), at the cost of return: it finishes below SPY.
- **Where the outperformance comes from:** asset selection explains about 20 points of CAGR (equal weight vs SPY) and optimization about 9 (max Sharpe vs equal weight). The larger part depends on a choice made with hindsight.
- **Conclusion:** in this period and with these assets, optimizing beat equal weighting. It does not show that it will happen again.

## Limitations

- **Hindsight bias:** the assets were chosen in 2026, knowing which companies had done well. Equal weighting these assets already beat SPY by about 20 points of CAGR.
- **Short, favorable test:** three years, strong for technology and gold. This is not evidence that the result will repeat.
- **Noisy estimates:** expected returns are very uncertain, and optimal weights are fragile. Monte Carlo and SciPy reached similar Sharpe ratios with very different weights.
- **Simplifications:** daily rebalancing, no transaction costs or taxes, constant risk-free rate per period.