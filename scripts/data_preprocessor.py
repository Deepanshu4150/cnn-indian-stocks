import pandas as pd
import mplfinance as mpf

# Load and check INFY 15-min data
path = 'data/NSE_INFY, 15Min.csv'

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df['time'] = pd.to_datetime(df['time'])
    df = df.set_index('time')
    print(f"Data loaded: {len(df)} rows")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    print("\nData statistics:")
    print(df.describe())
    return df

if __name__ == '__main__':
    df = load_data(path)

    # Check for missing values
    missing = df.isnull().sum()
    print(f"\nMissing values per column:\n{missing}")
    
    # Check data frequency
    diff = df.index.to_series().diff().dropna()
    print(f"\nData frequency analysis:\n{diff.describe()}")

    # Save preprocessed data
    df.to_csv('data/INFY_preprocessed.csv')
    print("\n✅ Preprocessed data saved for next steps!")
