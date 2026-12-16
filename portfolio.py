# This script calculates portfolio metrics (return, volatility, Sharpe ratio) based on expected returns and covariance matrix of asset returns.
# It loads the estimates from CSV files and provides a function which receives some weights (w) and returns the metrics for a given set of weights. 

from pathlib import Path
import numpy as np
import pandas as pd


RISK_FREE = 0.01  # Approx. average US T-bill yield, 2015-2022
directory = Path(__file__).parent / "data" # Charge the directory where the CSV files are stored


# Load the estimates from stats.py
def load_estimates() -> tuple:
    mu = pd.read_csv(directory / "mu.csv", index_col=0).iloc[:, 0]
    cov = pd.read_csv(directory / "cov.csv", index_col=0)
    # Verifies data pairs have the same tickers in the same order
    assert list(mu.index) == list(cov.columns)
    return mu, cov

# Calculate portfolio metrics: return, volatility and Sharpe ratio
def portfolio_metrics(weights, mu, cov, risk_free=RISK_FREE) -> tuple:
    """Annualized return, volatility and Sharpe ratio of a portfolio."""
    weights = np.asarray(weights) # Coverts list or pd.Series to np.array
    assert np.isclose(weights.sum(), 1), "Weights must sum to 1" # Verifies that the weights sum to 1
    assert (weights >= 0).all(), "No short selling" # Verifies that all weights are non-negative

    ret = weights @ mu.values                       # Annualized expected return of the portfolio: multiplying the matrixes
    vol = np.sqrt(weights @ cov.values @ weights)   # Annualized volatility of the portfolio: sqrt(w^T * cov * w)
    sharpe = (ret - risk_free) / vol                # Sharpe ratio: excess return per unit of risk
    return ret, vol, sharpe


# Main execution
if __name__ == "__main__":
    mu, cov = load_estimates()
    n = len(mu)

    # If portfolio_metrics has a bug, Monte Carlo may produce credible but wrong results, so we first test it on portfolios 
    # whose values we can check.

    # Test 1: equal weights
    equal = np.ones(n) / n # np.ones() creates an n-dimensional array of ones, divided by n to get equal weights
    print(f"Equal weight: {np.round(portfolio_metrics(equal, mu, cov), 3)}" )

    # Test 2: 100% MSFT (it may be any other ticker) must match the stats table (mu and cov)
    only_msft = (mu.index == "MSFT").astype(float)
    print(f"Only MSFT: {np.round(portfolio_metrics(only_msft, mu, cov), 3)}")