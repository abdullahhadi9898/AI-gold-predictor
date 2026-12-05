import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def train():
    print("🧠 Loading new Yahoo Finance data...")
    df = pd.read_csv('data/processed/gold_training_data.csv')
    
    features = ['SMA_20', 'Price_Change_Pct', 'Candle_Range']
    X = df[features]
    y = df['Target']
    
    # Time-series split (No shuffling!)
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    print("⚙️ Training Random Forest on 4,500+ candles...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"✅ Model Accuracy on unseen data: {acc * 100:.2f}%")
    
    joblib.dump(model, 'ai_engine/gold_model.pkl')
    print("💾 New AI Brain saved to ai_engine/gold_model.pkl")

if __name__ == "__main__":
    train()