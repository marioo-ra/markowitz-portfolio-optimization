# This script applies the weights chosen on train data (2015-2022) to the test period (2023-2025); both sets were defined in data.py.
# An equal-weight portfolio and SPY (the ETF) are used as benchmarks to compare against the optimal portfolios.
# No transaction costs, daily rebalancing assumed.


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from portfolio import directory


TRADING_DAYS = 252
RISK_FREE_TEST = 0.047 # Approx. average US T-bill yield, 2023-2025
BENCHMARK = "SPY"      # ETF that tracks the S&P 500


test = pd.read_csv(directory / "test.csv", index_col=0, parse_dates=True)       # Reads data of the test set
optimal = pd.read_csv(directory / "optimal_weights.csv", index_col=0)           # Reads the optimal weights
optimal["equal_weight"] = 1 / len(optimal)                                      # Adds an equal-weight baseline portfolio

returns = test.pct_change().dropna()
# Daily return of each portfolio (assuming daily rebalancing)
portfolios = returns @ optimal.loc[returns.columns] # Portfolio inherit optimal columns (max_sharpe, min_vol, equal_weight)

# Benchmark (SPY) over exactly the same days
data = yf.download([BENCHMARK], start=test.index[0], auto_adjust=True,
                   end=test.index[-1] + pd.Timedelta(days=1))
prices = data["Close"][BENCHMARK].reindex(test.index)
if prices.isna().any():
    raise ValueError("Benchmark download failed or has missing days") # ValueError if any data is null
portfolios[BENCHMARK] = prices.pct_change().dropna() # Adds a column for benchmark data

# Metrics calculated on the portfolios variable
wealth = (1 + portfolios).cumprod()                 # Hoy each dollar evolves
mean = portfolios.mean() * TRADING_DAYS             # Annualized mean return 
vol = portfolios.std() * np.sqrt(TRADING_DAYS)      # Annualized volatility (std dev) 
years = len(portfolios) / TRADING_DAYS              # Test duration
peak = wealth.cummax().clip(lower=1)                # Peak reached per day, the initial capital also counts

# Create and saves a DataFrame in which each row is a portfolio with columns: max_sharpe, min_vol, equal_weight, SPY
summary = pd.DataFrame({
    "return": mean,                                
    "volatility": vol,                              
    "sharpe": (mean - RISK_FREE_TEST) / vol,        # Sharpe ratio using the test-period risk-free rate
    "cagr": wealth.iloc[-1] ** (1 / years) - 1,     # Compound Annual Growth Rate
    "max_drawdown": (wealth / peak - 1).min(),      # Worst peak-to-trough decline
})
print(summary.round(3).to_string())
summary.to_csv(directory / "test_summary.csv")


# Plot cumulative growth of 1 USD
ax = wealth.plot(figsize=(11, 6))
ax.set_title("Out-of-sample growth of 1 USD (test 2023-2025)")
ax.set_ylabel("Portfolio value")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig(directory / "test_performance.png", dpi=150)
plt.show()