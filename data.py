from pathlib import Path
import yfinance as yf


# Tickers to download data for
TICKERS = [
    'AAPL', 'AMD', 'AMZN', 'BABA',
    'GLD', 'GOOGL', 'INTC', 'JNJ',
    'META', 'MSFT', 'NFLX', 'NVDA',
    'TLT', 'TSLA', 'XOM'
    ]
  
# Date range for the data
BEGIN_DATE = "2015-01-01"   
END_DATE = "2026-01-01"

# Cut-off date for analysis
CUT_DATE = "2023-01-01"


# Download the data from Yahoo Finance
data = yf.download(TICKERS, start=BEGIN_DATE, end=END_DATE, auto_adjust=True) # auto_adjust=True means that the data will be adjusted for splits and dividends, which is important for accurate analysis.
prices = data['Close'][TICKERS] # Sets the columns order

# Check if the data is downloaded correctly
empty = prices.columns[prices.isna().all()].tolist()
if prices.empty or empty:
    raise ValueError(f"Data download failed for tickers: {empty}. Please check the ticker symbols and try again.")
print(f"Missing values per asset:\n{prices.isna().sum()}")
prices = prices.dropna()

# Training and test sets
train = prices[prices.index < CUT_DATE]
test = prices[prices.index >= CUT_DATE]

# Saving
directory = Path('data')
directory.mkdir(exist_ok=True)
train.to_csv(directory / "train.csv")
test.to_csv(directory / 'test.csv')

print(f"Train: {len(train)} days  |  Test: {len(test)} days")