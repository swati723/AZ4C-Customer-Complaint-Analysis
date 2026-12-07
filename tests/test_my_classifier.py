
from reviews import classify, weekly_report


def test_empty_classification():
    assert classify([]) == []


def test_classification_output_format():

    reviews = [
        "Food arrived very late",
        "The food was cold",
        "I loved the food"
    ]

    results = classify(reviews)

    assert len(results) == len(reviews)

    for result in results:
        assert result["theme"] in (
            "late_delivery",
            "cold_food",
            "wrong_item",
            "rude_staff",
            "price",
            "app_issue",
            "other"
        )

        assert result["sentiment"] in (
            "positive",
            "negative",
            "neutral"
        )


def test_weekly_report_counts_negative_reviews():

    reviews = [
        {
            "date": "2026-12-01",
            "text": "Food arrived late",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-12-02",
            "text": "Food was cold",
            "theme": "cold_food",
            "sentiment": "negative"
        },
        {
            "date": "2026-12-03",
            "text": "Another late order",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-12-04",
            "text": "Loved the food",
            "theme": "other",
            "sentiment": "positive"
        }
    ]

    result = weekly_report(reviews, "2026-12-01")

    assert result[0]["theme"] == "late_delivery"
    assert result[0]["count"] == 2
    assert result[0]["example"] == "Food arrived late"


def test_weekly_report_ignores_other_and_neutral():

    reviews = [
        {
            "date": "2026-12-01",
            "text": "Food was okay",
            "theme": "other",
            "sentiment": "neutral"
        }
    ]

    result = weekly_report(reviews, "2026-12-01")

    assert result == []


def test_weekly_report_ignores_reviews_outside_week():

    reviews = [
        {
            "date": "2026-12-01",
            "text": "Late delivery",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-12-09",
            "text": "Cold food",
            "theme": "cold_food",
            "sentiment": "negative"
        }
    ]

    result = weekly_report(reviews, "2026-12-01")

    assert len(result) == 1
    assert result[0]["theme"] == "late_delivery"
