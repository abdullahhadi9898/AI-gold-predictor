import yfinance as yf
import pandas as pd
import os

def fetch_historical():
    print("📡 Connecting to Yahoo Finance Cloud...")
    
    # GC=F is Gold Futures. It is the most reliable XAUUSD ticker on Yahoo Finance.
    ticker = yf.Ticker("GC=F")
    
    # Fetch 60 days of 15-minute candles
    print("⏳ Downloading 60 days of 15-minute data...")
    df = ticker.history(period="60d", interval="15m")
    
    if df.empty:
        print("❌ Failed to fetch data. Check your internet connection.")
        return
        
    # Clean up the data
    df.reset_index(inplace=True)
    df.rename(columns={'Datetime': 'time'}, inplace=True)
    
    print(f"📊 Raw data fetched: {len(df)} candles.")
    
    # Feature Engineering (Translating raw prices into AI features)
    print("🧠 Calculating features...")
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['Price_Change_Pct'] = df['Close'].pct_change() * 100
    df['Candle_Range'] = df['High'] - df['Low']
    
    # Target: Did the price go UP in the next candle? (1 = Yes, 0 = No)
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Drop rows with missing data
    df = df.dropna()
    
    # Save to CSV
    os.makedirs('data/processed', exist_ok=True)
    output_path = 'data/processed/gold_training_data.csv'
    df.to_csv(output_path, index=False)
    
    print(f"✅ SUCCESS! Saved {len(df)} clean rows to {output_path}")

if __name__ == "__main__":
    fetch_historical()