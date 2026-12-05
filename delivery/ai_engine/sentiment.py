import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def analyze_sentiment():
    print("📡 Fetching latest Gold news from Yahoo Finance...")
    
    # FIX: Use "GLD" (Gold ETF) for news. "GC=F" (Futures) often has no news feed.
    news_ticker = yf.Ticker("GLD")
    news = news_ticker.news
    
    if not news:
        print("⚠️ No news found right now.")
        return 0.0

    # Initialize the VADER AI analyzer
    analyzer = SentimentIntensityAnalyzer()
    
    total_score = 0
    count = 0
    
    print("\n--- 📰 ANALYZING HEADLINES ---")
    # Analyze the top 10 most recent headlines
    for article in news[:10]:
        # Safely extract the title (handles different yfinance formats)
        title = article.get('title', '')
        if not title:
            content = article.get('content', {})
            if isinstance(content, dict):
                title = content.get('title', '')
        
        # Skip if the title is still blank
        if not title:
            continue
            
        # VADER gives a score from -1 (Very Negative) to +1 (Very Positive)
        score = analyzer.polarity_scores(title)['compound']
        
        total_score += score
        count += 1
        
        # Print what the AI thinks of each headline
        if score > 0.05:
            mood = "🟢 Bullish"
        elif score < -0.05:
            mood = "🔴 Bearish"
        else:
            mood = "⚪ Neutral"
            
        print(f"{mood} ({score:.2f}): {title}")

    # Calculate the average market sentiment
    avg_sentiment = total_score / count if count > 0 else 0
    
    print(f"\n🧠 FINAL MARKET SENTIMENT SCORE: {avg_sentiment:.2f}")
    print("(-1.0 is Extreme Fear/Bearish | +1.0 is Extreme Greed/Bullish)")
    
    return avg_sentiment

if __name__ == "__main__":
    analyze_sentiment()