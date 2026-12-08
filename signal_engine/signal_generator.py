import yfinance as yf
import pandas as pd
import joblib
import sys
import os
from dotenv import load_dotenv
from supabase import create_client, Client

# Load .env file immediately
load_dotenv()

# Allow imports from parent folders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai_engine.sentiment import analyze_sentiment
from delivery.dispatcher import send_to_discord, send_to_gmail


def get_supabase_client():
    """Create and return a Supabase client from environment variables."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL or SUPABASE_KEY not set in .env")
    return create_client(url, key)


def generate_signal():
    print("🚀 INITIALIZING GOLD SIGNAL ENGINE...\n")

    # Initialize Supabase client at the VERY TOP of the function
    supabase = get_supabase_client()
    print("🔗 Supabase client initialized.")

    print("📡 Fetching live market data...")
    ticker = yf.Ticker("GC=F")
    df = ticker.history(period="5d", interval="15m")

    if df.empty:
        print("❌ No live data available.")
        return

    current_price = float(df['Close'].iloc[-1])
    df['TR'] = df['High'] - df['Low']
    atr = df['TR'].mean()

    print("🧠 Consulting AI Brain...")
    model = joblib.load('ai_engine/gold_model.pkl')

        # Calculate the 5 features the new XGBoost brain expects
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    
    df['BB_Mid'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Mid'] - (df['BB_Std'] * 2)
    
    df = df.dropna()

    if not df.empty:
        # Pass the 5 features to the new brain
        feats = ["SMA_20", "RSI", "MACD", "BB_Upper", "BB_Lower"]
        d = int(model.predict(df[feats].iloc[[-1]])[0])

    latest_features = df[["SMA_20", "Price_Change_Pct", "Candle_Range"]].iloc[[-1]]
    ai_prediction = model.predict(latest_features)[0]
    ai_direction = "UP" if ai_prediction == 1 else "DOWN"

    print("📰 Analyzing Market Sentiment...")
    sentiment_score = analyze_sentiment()

    print("\n--- ⚖️ MAKING FINAL DECISION ---")
    signal = "NO TRADE"
    reason = ""
    stop_loss = 0
    take_profit = 0

    if ai_direction == "UP" and sentiment_score > -0.1:
        signal = "BUY / LONG 📈"
        reason = "AI predicts UP + News is Neutral/Bullish"
        stop_loss = current_price - (1.5 * atr)
        take_profit = current_price + (2.0 * atr)
    elif ai_direction == "DOWN" and sentiment_score < 0.1:
        signal = "SELL / SHORT 📉"
        reason = "AI predicts DOWN + News is Neutral/Bearish"
        stop_loss = current_price + (1.5 * atr)
        take_profit = current_price - (2.0 * atr)
    else:
        reason = f"AI says {ai_direction} but Sentiment ({sentiment_score:.2f}) disagrees. Stay safe!"

    print("\n" + "=" * 45)
    print(f"🚨 XAUUSD SIGNAL: {signal}")
    print("=" * 45)
    print(f"📊 Entry Price:  ${current_price:.2f}")
    if signal != "NO TRADE":
        print(f"🛑 Stop Loss:    ${stop_loss:.2f}")
        print(f"🎯 Take Profit:  ${take_profit:.2f}")
    print(f"🧠 AI Prediction:  {ai_direction}")
    print(f"📰 Sentiment Score: {sentiment_score:.2f}")
    print(f"💡 Reason: {reason}")
    print("=" * 45 + "\n")

    # 1. ALWAYS save market snapshot (even on NO TRADE)
    print("💾 Saving market snapshot to Supabase...")
    try:
        supabase.table("market_data").insert({
            "price": current_price,
            "ai_prediction": ai_direction,
            "sentiment_score": sentiment_score,
            "signal_generated": signal
        }).execute()
        print("✅ Market data saved to database!")
    except Exception as e:
        print(f"❌ Failed to save market data: {e}")

    # 2. ONLY save signal + send alerts if we are trading
    if signal != "NO TRADE":
        signal_payload = {
            'signal': signal,
            'entry': current_price,
            'sl': stop_loss,
            'tp': take_profit,
            'ai_direction': ai_direction,
            'sentiment': sentiment_score,
            'reason': reason
        }
        print("📡 Dispatching alerts...")
        send_to_discord(signal_payload)
        send_to_gmail(signal_payload)

        try:
            supabase.table("signals").insert({
                "signal_type": signal,
                "entry_price": current_price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "ai_direction": ai_direction,
                "sentiment_score": sentiment_score,
                "status": "PENDING"
            }).execute()
            print("✅ Signal saved to database!")
        except Exception as e:
            print(f"❌ Failed to save signal: {e}")
    else:
        print("💤 No trade generated. Alerts skipped.")


if __name__ == "__main__":
    try:
        generate_signal()
    except Exception as e:
        import traceback
        print("💥💥💥 FATAL ERROR IN SCRIPT 💥💥💥")
        traceback.print_exc()
        raise
