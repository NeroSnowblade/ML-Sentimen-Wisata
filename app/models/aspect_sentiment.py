"""Random Forest based Aspect Sentiment classifier tuned for Indonesian reviews."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.utils import shuffle

from app.preprocessing.text_cleaner import clean_text
from app.utils.aspect_config import ASPECTS, ASPECT_SPECS


class AspectSentimentModel:
    """Train and serve RandomForest classifiers for each tourism aspect."""

    def __init__(
        self,
        model_dir: Path | None = None,
        random_state: int = 42,
        min_training_samples: int = 40,
    ) -> None:
        self.model_dir = model_dir or Path(__file__).resolve().parent / "artifacts"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.min_training_samples = min_training_samples

        self._models: Dict[str, Pipeline] = {}
        self._normalized_keywords: Dict[str, List[str]] = {
            aspect: [clean_text(keyword) for keyword in spec.keywords]
            for aspect, spec in ASPECT_SPECS.items()
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ensure_ready(self) -> None:
        if self._models:
            return

        if self._load_models():
            return

        self._train_all()
        self._persist_models()

    def predict(self, texts: Iterable[str]) -> List[Dict[str, str]]:
        self.ensure_ready()

        results: List[Dict[str, str]] = []
        for text in texts:
            cleaned = clean_text(text)
            tokens = cleaned.split()
            aspect_sentiments: Dict[str, str] = {}

            for aspect in ASPECTS:
                if not self._mentions_aspect(aspect, cleaned, tokens):
                    aspect_sentiments[aspect] = "Null"
                    continue

                model = self._models[aspect]
                prediction = model.predict([cleaned])[0]
                aspect_sentiments[aspect] = prediction

            results.append(aspect_sentiments)

        return results

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------
    def _train_all(self) -> None:
        for aspect in ASPECTS:
            texts, labels = self._build_training_corpus(aspect)
            model = self._build_pipeline()
            model.fit(texts, labels)
            self._models[aspect] = model

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=2500,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        random_state=self.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def _build_training_corpus(self, aspect: str) -> tuple[list[str], list[str]]:
        spec = ASPECT_SPECS[aspect]
        texts: List[str] = []
        labels: List[str] = []

        def add_samples(samples: Iterable[str], label: str) -> None:
            for sentence in samples:
                variants = self._augment_sentence(sentence)
                texts.extend(variants)
                labels.extend([label] * len(variants))

        add_samples(spec.positive_seeds, "Positif")
        add_samples(spec.negative_seeds, "Negatif")
        add_samples(spec.neutral_seeds, "Netral")
        add_samples(spec.null_seeds, "Null")

        cleaned_texts = [clean_text(text) for text in texts]

        if len(cleaned_texts) < self.min_training_samples:
            # Duplicate the dataset to give the forest a bit more variety.
            multiplier = int(np.ceil(self.min_training_samples / len(cleaned_texts)))
            cleaned_texts = cleaned_texts * multiplier
            labels = labels * multiplier

        cleaned_texts, labels = shuffle(
            cleaned_texts, labels, random_state=self.random_state
        )
        return cleaned_texts, labels

    def _augment_sentence(self, sentence: str) -> List[str]:
        base = clean_text(sentence)
        variants = {base}

        if "sangat" in base and "banget" not in base:
            variants.add(base.replace("sangat", "banget"))
        if "banget" in base:
            variants.add(base.replace("banget", "sekali"))
        if "sekali" in base and "banget" not in base:
            variants.add(base.replace("sekali", "banget"))
        if len(base.split()) > 4 and "banget" not in base:
            variants.add(f"{base} banget")
        if "tidak" in base:
            variants.add(base.replace("tidak", "nggak"))
        if "kurang" in base:
            variants.add(base.replace("kurang", "ga begitu"))

        return [variant for variant in variants if variant]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _persist_models(self) -> None:
        for aspect, model in self._models.items():
            path = self.model_dir / f"{aspect}_rf.joblib"
            joblib.dump(model, path)

    def _load_models(self) -> bool:
        loaded_any = False
        for aspect in ASPECTS:
            path = self.model_dir / f"{aspect}_rf.joblib"
            if not path.exists():
                continue
            model: Pipeline = joblib.load(path)
            self._models[aspect] = model
            loaded_any = True
        return loaded_any and len(self._models) == len(ASPECTS)

    # ------------------------------------------------------------------
    # Aspect keyword detection
    # ------------------------------------------------------------------
    def _mentions_aspect(self, aspect: str, cleaned_text: str, tokens: List[str]) -> bool:
        keywords = self._normalized_keywords.get(aspect, [])
        token_set = set(tokens)

        for keyword in keywords:
            if " " in keyword:
                if keyword and keyword in cleaned_text:
                    return True
            elif keyword in token_set:
                return True
        return False
