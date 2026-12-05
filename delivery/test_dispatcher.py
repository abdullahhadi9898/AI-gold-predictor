import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from delivery.dispatcher import send_to_discord, send_to_gmail

# A FAKE signal payload to test the delivery pipeline
test_signal = {
    'signal': 'BUY / LONG 📈',
    'entry': 3783.30,
    'sl': 3770.50,
    'tp': 3810.00,
    'ai_direction': 'UP',
    'sentiment': 0.45,
    'reason': 'TEST ALERT — Verifying Discord + Gmail delivery pipeline is live.'
}

print("🧪 TESTING DELIVERY PIPELINE...\n")
send_to_discord(test_signal)
send_to_gmail(test_signal)
print("\n✅ Test dispatch complete. Check Discord + Gmail!")