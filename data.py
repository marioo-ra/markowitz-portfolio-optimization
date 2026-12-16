# This script downloads the historical daily prices of a list of tickers from Yahoo Finance, splits the data into training and test sets and saves them in a CSV file. 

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

# Cut date for analysis: it separates training and test sets
CUT_DATE = "2023-01-01"


# Download the data from Yahoo Finance, with auto_adjust=True the data will be adjusted for splits and dividends, which is important for accurate analysis
data = yf.download(TICKERS, start=BEGIN_DATE, end=END_DATE, auto_adjust=True) 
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

# Saving the data in CSV files
directory = Path(__file__).parent / "data" # Charge the directory where the CSV files are stored
directory.mkdir(exist_ok=True)
train.to_csv(directory / "train.csv")
test.to_csv(directory / 'test.csv')

print(f"Train: {len(train)} days  |  Test: {len(test)} days")