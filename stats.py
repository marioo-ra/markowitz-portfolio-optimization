# This script makes a statistical analysis of the training set, calculating the expected returns, covariance matrix, volatility and correlations.
# Turning the daily prices into percentage returns, it saves the expected returns and covariance matrix in CSV files, and the correlation heatmap 
# in a PNG file which can be used to visualize the correlations between the assets. The main variables are:
# 1. mu: expected returns, a vector of length 15 (number of assets in the TICKERS list (see data.py))
# 2. cov: covariance matrix, a 15 x 15 matrix which measures how the assets move together, with diagonal elements being the variances of each asset

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


TRADING_DAYS = 252 # market opened days per year
directory = Path(__file__).parent / "data" # Charge the directory where the CSV files are stored

train = pd.read_csv(directory / 'train.csv', index_col=0, parse_dates=True)

# Transform train table into a daily percentage returns
returns = train.pct_change().dropna() # R_t = \frac{P_t - P_{t-1}}{P_{t-1}}

# Annualized estimates
mu = returns.mean() * TRADING_DAYS                              # Annualized expected return 
cov = returns.cov() * TRADING_DAYS                              # Annualized covariances matrix
vol = pd.Series(np.sqrt(np.diag(cov)), index=cov.columns)       # Annualized volatility, standard deviation
corr = returns.corr()                                           # Correlations matrix

# Visual summary
summary = pd.DataFrame({"return": mu, "volatility": vol}) # mu and vol in a single table       
print(summary.sort_values("return", ascending=False).round(3))

# Exporting data
mu.to_csv(directory / "mu.csv")
cov.to_csv(directory / "cov.csv")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))
image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.columns)
fig.colorbar(image, label="Correlation")
ax.set_title("Daily return correlations (train)")
fig.tight_layout()
fig.savefig(directory / "correlation.png", dpi=150)
plt.show()