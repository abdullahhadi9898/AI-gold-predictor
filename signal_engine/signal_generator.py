from dotenv import load_dotenv
load_dotenv()   # 👈 THIS loads the .env file so os.getenv() can see the keys
from supabase import create_client, Client
import os
import yfinance as yf
import pandas as pd
import joblib
import sys

# This allows us to import from the ai_engine and delivery folders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai_engine.sentiment import analyze_sentiment
from delivery.dispatcher import send_to_discord, send_to_gmail


def get_supabase_client():
    """Creates a Supabase client from the SUPABASE_URL / SUPABASE_KEY env vars.

    Raises a RuntimeError if the credentials are missing so that failures
    are loud and clear instead of silently writing nothing to the database.
    """
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise RuntimeError(
            "Supabase credentials missing! "
            f"SUPABASE_URL loaded: {bool(supabase_url)}, "
            f"SUPABASE_KEY loaded: {bool(supabase_key)}. "
            "Make sure the 'Create .env file' step in main.yml writes both secrets."
        )

    return create_client(supabase_url, supabase_key)


def generate_signal():
    print("🚀 INITIALIZING GOLD SIGNAL ENGINE...\n")

    print("📡 Fetching live market data...")
    ticker = yf.Ticker("GC=F")
    df = ticker.history(period="5d", interval="15m")

    if df.empty:
        print("❌ No live data available.")
        return

    # Calculate Volatility (ATR)
    df['TR'] = df['High'] - df['Low']
    atr = df['TR'].mean()
    current_price = df['Close'].iloc[-1]

    print("🧠 Consulting AI Brain...")
    model = joblib.load('ai_engine/gold_model.pkl')

    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['Price_Change_Pct'] = df['Close'].pct_change() * 100
    df['Candle_Range'] = df['High'] - df['Low']
    df = df.dropna()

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

    # TEST MODE: thresholds loosened so a signal always fires
    if ai_direction == "UP" and sentiment_score > -1.0:
        signal = "BUY / LONG 📈"
        reason = "AI predicts UP + News is Neutral/Bullish"
        stop_loss = current_price - (1.5 * atr)
        take_profit = current_price + (2.0 * atr)
    elif ai_direction == "DOWN" and sentiment_score < 1.0:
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

    # 🚀 TRIGGER THE DELIVERY SYSTEM & SAVE TO DATABASE
    print("📡 Dispatching alerts and saving data...")

    # Create the Supabase client ONCE up front. If credentials are missing,
    # this raises immediately and the workflow fails loudly (no silent green).
    supabase: Client = get_supabase_client()

    # 1. ALWAYS save the market snapshot (even if it's a NO TRADE)
    market_data = {
        "price": current_price,
        "ai_prediction": ai_direction,
        "sentiment_score": sentiment_score,
        "signal_generated": signal
    }
    supabase.table("market_data").insert(market_data).execute()
    print("✅ Market data saved to database!")

    # 2. ONLY save the signal and send alerts if we are actually trading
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
        send_to_discord(signal_payload)
        send_to_gmail(signal_payload)

        signal_data = {
            "signal_type": signal,
            "entry_price": current_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "ai_direction": ai_direction,
            "sentiment_score": sentiment_score,
            "status": "PENDING"
        }
        supabase.table("signals").insert(signal_data).execute()
        print("✅ Signal saved to database!")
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
