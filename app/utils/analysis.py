"""Helpers to aggregate per-review aspect predictions into per-location insights."""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List

import pandas as pd

from app.utils.aspect_config import ASPECTS


def build_review_dataframe(
    locations: Iterable[str], reviews: Iterable[str], predictions: List[Dict[str, str]]
) -> pd.DataFrame:
    frame = pd.DataFrame(predictions)
    frame.insert(0, "lokasi", list(locations))
    frame.insert(1, "review", list(reviews))
    return frame


def summarize_locations(review_df: pd.DataFrame) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []

    for lokasi, group in review_df.groupby("lokasi"):
        location_summary: Dict[str, object] = {
            "lokasi": lokasi,
            "total_reviews": int(group.shape[0]),
            "aspects": {},
        }

        for aspect in ASPECTS:
            counts = Counter(group[aspect])
            total = sum(counts.values()) or 1
            distribution = {
                sentiment: {
                    "count": int(count),
                    "ratio": round(count / total, 4),
                }
                for sentiment, count in counts.items()
            }
            final_sentiment = _majority_vote(counts)
            location_summary["aspects"][aspect] = {
                "final_sentiment": final_sentiment,
                "distribution": distribution,
            }

        summaries.append(location_summary)

    return summaries


def _majority_vote(counts: Counter) -> str:
    if not counts:
        return "Null"
    most_common = counts.most_common()
    if len(most_common) == 1:
        return most_common[0][0]

    top_count = most_common[0][1]
    candidates = [sentiment for sentiment, count in most_common if count == top_count]

    priority_order = ["Positif", "Netral", "Negatif", "Null"]
    for sentiment in priority_order:
        if sentiment in candidates:
            return sentiment
    return candidates[0]
