
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
from pathlib import Path
from datetime import datetime, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other"
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load all reviews from the CSV file."""

    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_text(text: str) -> str:
    """Basic text cleaning."""

    if text is None:
        return ""

    return str(text).lower().strip()


def build_model():
    """Create a TF-IDF and Naive Bayes classification model."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                analyzer="word",
                strip_accents="unicode",
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            MultinomialNB(alpha=0.3)
        )
    ])


def train_models():
    """Train separate models for theme and sentiment."""

    reviews = load_reviews()

    labelled = [
        review for review in reviews
        if review["text"].strip()
        and review["theme"] in THEMES
        and review["sentiment"] in SENTIMENTS
    ]

    if len(labelled) < 2:
        raise ValueError(
            "Not enough labelled reviews. Generate your dataset first."
        )

    texts = [clean_text(review["text"]) for review in labelled]

    themes = [review["theme"] for review in labelled]

    sentiments = [review["sentiment"] for review in labelled]

    theme_model = build_model()
    sentiment_model = build_model()

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    return theme_model, sentiment_model


# Train models once when the module is first imported.
_THEME_MODEL, _SENTIMENT_MODEL = train_models()


def classify(texts: list[str]) -> list[dict]:
    """Predict theme and sentiment for each review."""

    if not texts:
        return []

    cleaned_texts = [clean_text(text) for text in texts]

    results = []

    # Handle empty reviews separately.
    valid_indexes = [
        i for i, text in enumerate(cleaned_texts)
        if text
    ]

    predictions = {}

    if valid_indexes:
        valid_texts = [
            cleaned_texts[i] for i in valid_indexes
        ]

        predicted_themes = _THEME_MODEL.predict(valid_texts)
        predicted_sentiments = _SENTIMENT_MODEL.predict(valid_texts)

        for index, theme, sentiment in zip(
            valid_indexes,
            predicted_themes,
            predicted_sentiments
        ):
            predictions[index] = {
                "theme": str(theme),
                "sentiment": str(sentiment)
            }

    for i, text in enumerate(cleaned_texts):

        if not text:
            results.append({
                "theme": "other",
                "sentiment": "neutral"
            })

        else:
            results.append(predictions[i])

    return results


# def weekly_report(
#     reviews: list[dict],
#     week_start: str
# ) -> list[dict]:
#     """Generate the top three negative complaint themes for a week."""

#     start_date = datetime.strptime(
#         week_start, "%Y-%m-%d"
#     ).date()

#     end_date = start_date + timedelta(days=6)

#     selected_reviews = []

#     # First select reviews belonging to the requested week.
#     for index, review in enumerate(reviews):

#         try:
#             review_date = datetime.strptime(
#                 review["date"], "%Y-%m-%d"
#             ).date()
#         except (ValueError, TypeError, KeyError):
#             continue

#         if start_date <= review_date <= end_date:
#             selected_reviews.append(
#                 (index, review_date, review)
#             )

#     # Classify reviews that do not already have both labels.
#     missing = [
#         item for item in selected_reviews
#         if not item[2].get("theme")
#         or not item[2].get("sentiment")
#     ]

#     missing_predictions = classify([
#         item[2].get("text", "")
#         for item in missing
#     ])

#     prediction_by_index = {
#         item[0]: prediction
#         for item, prediction in zip(
#             missing, missing_predictions
#         )
#     }

#     # Count negative complaints by theme.
#     counts = {}

#     for index, review_date, review in selected_reviews:

#         if (
#             review.get("theme")
#             and review.get("sentiment")
#         ):
#             theme = review["theme"]
#             sentiment = review["sentiment"]

#         else:
#             prediction = prediction_by_index[index]

#             theme = prediction["theme"]
#             sentiment = prediction["sentiment"]

#         if sentiment != "negative":
#             continue

#         if theme == "other" or theme not in THEMES:
#             continue

#         if theme not in counts:
#             counts[theme] = {
#                 "count": 0,
#                 "example": review.get("text", ""),
#                 "earliest_date": review_date,
#                 "earliest_index": index
#             }

#         counts[theme]["count"] += 1

#         # Keep the earliest example.
#         if (
#             review_date,
#             index
#         ) < (
#             counts[theme]["earliest_date"],
#             counts[theme]["earliest_index"]
#         ):
#             counts[theme]["example"] = review.get("text", "")
#             counts[theme]["earliest_date"] = review_date
#             counts[theme]["earliest_index"] = index

#     # Highest count first, alphabetical order for ties.
#     sorted_themes = sorted(
#         counts.items(),
#         key=lambda item: (
#             -item[1]["count"],
#             item[0]
#         )
#     )

#     result = []

#     for theme, details in sorted_themes[:3]:

#         result.append({
#             "theme": theme,
#             "count": details["count"],
#             "example": details["example"]
#         })

#     return result



def weekly_report(
    reviews: list[dict],
    week_start: str
) -> list[dict]:
    """Generate the top three negative complaint themes for a week."""

    start_date = datetime.strptime(
        week_start, "%Y-%m-%d"
    ).date()

    end_date = start_date + timedelta(days=6)

    selected_reviews = []

    # Select reviews belonging to the requested week.
    for index, review in enumerate(reviews):

        try:
            review_date = datetime.strptime(
                review["date"], "%Y-%m-%d"
            ).date()
        except (ValueError, TypeError, KeyError):
            continue

        if start_date <= review_date <= end_date:
            selected_reviews.append(
                (index, review_date, review)
            )

    # Classify reviews that are missing either label.
    missing = [
        item for item in selected_reviews
        if not item[2].get("theme")
        or not item[2].get("sentiment")
    ]

    missing_predictions = classify([
        item[2].get("text", "")
        for item in missing
    ])

    prediction_by_index = {
        item[0]: prediction
        for item, prediction in zip(
            missing, missing_predictions
        )
    }

    counts = {}

    # Count only negative complaints.
    for index, review_date, review in selected_reviews:

        if (
            review.get("theme")
            and review.get("sentiment")
        ):
            theme = review["theme"]
            sentiment = review["sentiment"]

        else:
            prediction = prediction_by_index[index]

            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        if sentiment != "negative":
            continue

        if theme == "other" or theme not in THEMES:
            continue

        if theme not in counts:
            counts[theme] = {
                "count": 0,
                "example": "",
                "earliest_date": None,
                "earliest_index": None
            }

        counts[theme]["count"] += 1

        # Select the earliest negative example for this theme.
        if (
            counts[theme]["earliest_date"] is None
            or (review_date, index) < (
                counts[theme]["earliest_date"],
                counts[theme]["earliest_index"]
            )
        ):
            counts[theme]["example"] = review.get("text", "")
            counts[theme]["earliest_date"] = review_date
            counts[theme]["earliest_index"] = index

    # Sort by complaint count, then alphabetically.
    sorted_themes = sorted(
        counts.items(),
        key=lambda item: (
            -item[1]["count"],
            item[0]
        )
    )

    result = []

    for theme, details in sorted_themes[:3]:
        result.append({
            "theme": theme,
            "count": details["count"],
            "example": details["example"]
        })

    return result

