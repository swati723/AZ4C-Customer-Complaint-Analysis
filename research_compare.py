
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from reviews.classifier import (
    load_reviews,
    clean_text,
    build_model,
    THEMES,
    SENTIMENTS
)


def keyword_classify(text):
    """Simple keyword-based baseline."""

    text = clean_text(text)

    rules = {
        "late_delivery": [
            "late", "delay", "delayed", "waiting",
            "waited", "der se", "bahut late"
        ],
        "cold_food": [
            "cold", "thanda", "thandi", "thande",
            "ice cold"
        ],
        "wrong_item": [
            "wrong", "missing", "incorrect",
            "not received", "missing item"
        ],
        "rude_staff": [
            "rude", "shouted", "arrogant",
            "bad behaviour", "badtameez"
        ],
        "price": [
            "expensive", "costly", "price",
            "charges", "fee", "overpriced"
        ],
        "app_issue": [
            "payment", "refund", "coupon",
            "app", "crash", "deducted"
        ]
    }

    positions = []

    for theme, keywords in rules.items():

        for keyword in keywords:
            position = text.find(keyword)

            if position >= 0:
                positions.append((position, theme))

    if positions:
        theme = min(positions)[1]
    else:
        theme = "other"

    negative_words = [
        "bad", "late", "cold", "wrong", "rude",
        "missing", "terrible", "worst", "disappointed",
        "not", "never", "poor", "problem"
    ]

    positive_words = [
        "good", "great", "love", "loved", "excellent",
        "amazing", "delicious", "fresh", "perfect"
    ]

    if any(word in text for word in negative_words):
        sentiment = "negative"
    elif any(word in text for word in positive_words):
        sentiment = "positive"
    else:
        sentiment = "neutral"

    return {
        "theme": theme,
        "sentiment": sentiment
    }


def main():

    reviews = load_reviews()

    labelled = [
        r for r in reviews
        if r["text"].strip()
        and r["theme"] in THEMES
        and r["sentiment"] in SENTIMENTS
    ]

    train, test = train_test_split(
        labelled,
        test_size=0.20,
        random_state=42
    )

    X_train = [clean_text(r["text"]) for r in train]
    X_test = [clean_text(r["text"]) for r in test]

    y_theme_train = [r["theme"] for r in train]
    y_theme_test = [r["theme"] for r in test]

    y_sent_train = [r["sentiment"] for r in train]
    y_sent_test = [r["sentiment"] for r in test]

    # Train two Naive Bayes models.
    theme_model = build_model()
    sentiment_model = build_model()

    theme_model.fit(X_train, y_theme_train)
    sentiment_model.fit(X_train, y_sent_train)

    # Measure training time separately.
    nb_start = time.perf_counter()

    # Predict on the held-out test data.
    nb_themes = theme_model.predict(X_test)
    nb_sentiments = sentiment_model.predict(X_test)

    nb_time = time.perf_counter() - nb_start

    # Measure keyword method.
    rule_start = time.perf_counter()

    rule_predictions = [
        keyword_classify(text) for text in X_test
    ]

    rule_time = time.perf_counter() - rule_start

    # Accuracy comparison.
    print("\nKEYWORD RULES")
    print(
        "Theme accuracy:",
        accuracy_score(
            y_theme_test,
            [p["theme"] for p in rule_predictions]
        )
    )
    print(
        "Sentiment accuracy:",
        accuracy_score(
            y_sent_test,
            [p["sentiment"] for p in rule_predictions]
        )
    )
    print(
        "Prediction time per 1000:",
        rule_time / len(X_test) * 1000
    )

    print("\nNAIVE BAYES")
    print(
        "Theme accuracy:",
        accuracy_score(y_theme_test, nb_themes)
    )
    print(
        "Sentiment accuracy:",
        accuracy_score(y_sent_test, nb_sentiments)
    )
    print(
        "Prediction time per 1000:",
        nb_time / len(X_test) * 1000
    )

    print("\nTraining reviews:", len(train))
    print("Testing reviews:", len(test))


if __name__ == "__main__":
    main()
