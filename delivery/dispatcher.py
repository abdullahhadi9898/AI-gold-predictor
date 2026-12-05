import requests
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv
import os

# Load the .env file
load_dotenv()

DISCORD_WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL")
GMAIL_USER = os.getenv("GMAIL_ADDRESS")
GMAIL_PASS = os.getenv("GMAIL_APP_PASSWORD")

def send_to_discord(signal_data):
    """Sends a beautifully formatted embed to Discord."""
    if not DISCORD_WEBHOOK:
        print("⚠️ Discord Webhook not configured.")
        return

    # Determine color based on signal (Green for Buy, Red for Sell)
    color = 5814783 if "BUY" in signal_data['signal'] else 15158332 # Green or Red

    payload = {
        "embeds": [{
            "title": f"🚨 XAUUSD SIGNAL: {signal_data['signal']}",
            "color": color,
            "fields": [
                {"name": "📊 Entry Price", "value": f"${signal_data['entry']:.2f}", "inline": True},
                {"name": "🛑 Stop Loss", "value": f"${signal_data['sl']:.2f}", "inline": True},
                {"name": "🎯 Take Profit", "value": f"${signal_data['tp']:.2f}", "inline": True},
                {"name": "🧠 AI Prediction", "value": signal_data['ai_direction'], "inline": True},
                {"name": "📰 Sentiment Score", "value": f"{signal_data['sentiment']:.2f}", "inline": True},
                {"name": "💡 Reason", "value": signal_data['reason'], "inline": False}
            ],
            "footer": {"text": "Powered by AI-Gold-Predictor Engine"}
        }]
    }
    
    try:
        requests.post(DISCORD_WEBHOOK, json=payload)
        print("✅ Signal sent to Discord!")
    except Exception as e:
        print(f"❌ Failed to send to Discord: {e}")

def send_to_gmail(signal_data):
    """Sends a professional HTML email alert."""
    if not GMAIL_USER or not GMAIL_PASS:
        print("⚠️ Gmail credentials not configured.")
        return

    msg = EmailMessage()
    msg['Subject'] = f"🚨 AI SIGNAL: {signal_data['signal']} for XAUUSD"
    msg['From'] = GMAIL_USER
    msg['To'] = GMAIL_USER # Sending to yourself for now

    # HTML Body
    html_content = f"""
    <div style="font-family: Arial, sans-serif; max-width: 600px; margin: auto; border: 1px solid #ddd; border-radius: 10px; overflow: hidden;">
        <div style="background-color: #1a1a1a; color: #f5c542; padding: 20px; text-align: center;">
            <h2 style="margin: 0;">XAUUSD AI TERMINAL</h2>
        </div>
        <div style="padding: 20px;">
            <h3 style="color: {'#10b981' if 'BUY' in signal_data['signal'] else '#e0301e'};">{signal_data['signal']}</h3>
            <p><strong>📊 Entry:</strong> ${signal_data['entry']:.2f}</p>
            <p><strong>🛑 Stop Loss:</strong> ${signal_data['sl']:.2f}</p>
            <p><strong>🎯 Take Profit:</strong> ${signal_data['tp']:.2f}</p>
            <hr>
            <p><strong>🧠 AI Prediction:</strong> {signal_data['ai_direction']}</p>
            <p><strong>📰 Sentiment:</strong> {signal_data['sentiment']:.2f}</p>
            <p><em>{signal_data['reason']}</em></p>
        </div>
    </div>
    """
    msg.set_content(html_content, subtype='html')

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(GMAIL_USER, GMAIL_PASS)
            smtp.send_message(msg)
        print("✅ Signal sent to Gmail!")
    except Exception as e:
        print(f"❌ Failed to send to Gmail: {e}")