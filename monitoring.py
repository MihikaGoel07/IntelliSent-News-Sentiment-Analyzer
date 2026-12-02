"""Lightweight prediction monitoring.

Previously this file tried to import PredictionMonitor from itself
(monitoring.py importing from "monitoring"), which crashed immediately
with a circular-import error, and it referenced app/request/jsonify/
model/vectorizer/logger that were never defined in this file. It was
never actually imported by app.py, so it just sat there broken and
unused.

This version defines PredictionMonitor for real and is imported and
used by app.py.
"""

import json
import os
from datetime import datetime, timezone


class PredictionMonitor:
    """Appends each prediction to a JSONL file for lightweight monitoring."""

    def __init__(self, log_path='logs/predictions.jsonl'):
        self.log_path = log_path
        os.makedirs(os.path.dirname(self.log_path) or '.', exist_ok=True)

    def log_prediction(self, text, prediction, confidence):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "text": text[:200],
            "sentiment": prediction,
            "confidence": confidence,
        }
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(record) + "\n")

    def get_stats(self):
        """Return basic counts of predictions logged so far, by sentiment."""
        if not os.path.exists(self.log_path):
            return {"total": 0, "by_sentiment": {}}

        by_sentiment = {}
        total = 0
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                sentiment = record.get("sentiment", "unknown")
                by_sentiment[sentiment] = by_sentiment.get(sentiment, 0) + 1
                total += 1

        return {"total": total, "by_sentiment": by_sentiment}
