import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class NewsAnalyzer:
    def __init__(self):
        self.sentiment_keywords = {
            "positive": ["победа", "выигрыш", "победил", "victory", "win", "хорош", "отличн"],
            "negative": ["проигрыш", "поражение", "проиграл", "loss", "defeat", "плох", "провал"],
            "neutral": ["ничья", "draw", "равн", "controversy", "скандал"],
        }

    def analyze_sentiment(self, articles: List[Dict]) -> Dict:
        positive = 0
        negative = 0
        neutral = 0

        for article in articles:
            text = f"{article.get('title', '')} {article.get('summary', '')}".lower()

            for keyword in self.sentiment_keywords["positive"]:
                if keyword in text:
                    positive += 1
                    break

            for keyword in self.sentiment_keywords["negative"]:
                if keyword in text:
                    negative += 1
                    break

            for keyword in self.sentiment_keywords["neutral"]:
                if keyword in text:
                    neutral += 1
                    break

        total = positive + negative + neutral
        if total == 0:
            return {"sentiment": "neutral", "confidence": 0.5}

        if positive > negative:
            result = {"sentiment": "positive", "confidence": positive / total}
        elif negative > positive:
            result = {"sentiment": "negative", "confidence": negative / total}
        else:
            result = {"sentiment": "neutral", "confidence": neutral / total}

        logger.debug("Sentiment: %s (pos=%d neg=%d neu=%d)", result["sentiment"], positive, negative, neutral)
        return result

    def extract_team_mentions(self, articles: List[Dict], team_name: str) -> int:
        count = 0
        for article in articles:
            text = f"{article.get('title', '')} {article.get('summary', '')}".lower()
            if team_name.lower() in text:
                count += 1
        return count

    def get_morale_impact(self, sentiment_data: Dict) -> float:
        sentiment = sentiment_data.get("sentiment", "neutral")
        confidence = sentiment_data.get("confidence", 0.5)
        if sentiment == "positive":
            return 1.0 + confidence * 0.1
        if sentiment == "negative":
            return 1.0 - confidence * 0.1
        return 1.0
