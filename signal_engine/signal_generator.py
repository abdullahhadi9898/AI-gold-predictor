from supabase import create_client, Client
import os
import yfinance as yf
import pandas as pd
import joblib
import sys
import os

# This allows us to import from the ai_engine and delivery folders
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai_engine.sentiment import analyze_sentiment
from delivery.dispatcher import send_to_discord, send_to_gmail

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
    supabase.table("market_data").insert(...).execute()
    if signal != "NO TRADE":
        supabase.table("signals").insert(...).execute()
        print(f"🛑 Stop Loss:    ${stop_loss:.2f}")
        print(f"🎯 Take Profit:  ${take_profit:.2f}")
    print(f"🧠 AI Prediction:  {ai_direction}")
    print(f"📰 Sentiment Score: {sentiment_score:.2f}")
    print(f"💡 Reason: {reason}")
    print("=" * 45 + "\n")

    # 🚀 TRIGGER THE DELIVERY SYSTEM & SAVE TO DATABASE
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

        # 💾 Save to Supabase Database
        try:
            supabase_url = os.getenv("SUPABASE_URL")
            supabase_key = os.getenv("SUPABASE_KEY")
            supabase: Client = create_client(supabase_url, supabase_key)
            
            data_to_insert = {
                "signal_type": signal,
                "entry_price": current_price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "ai_direction": ai_direction,
                "sentiment_score": sentiment_score
            }
            supabase.table("signals").insert(data_to_insert).execute()
            print("✅ Signal saved to database!")
        except Exception as e:
            print(f"❌ Failed to save to database: {e}")
    else:
        print("💤 No trade generated. Alerts skipped.")
