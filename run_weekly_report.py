
import csv
from collections import defaultdict
from datetime import datetime, timedelta

from reviews import weekly_report


DATA_FILE = "data/reviews.csv"


def main():

    with open(DATA_FILE, newline="", encoding="utf-8") as file:
        reviews = list(csv.DictReader(file))

    # Find the starting date of every week in the dataset.
    dates = [
        datetime.strptime(review["date"], "%Y-%m-%d").date()
        for review in reviews
        if review.get("date")
    ]

    if not dates:
        print("No review dates found.")
        return

    first_date = min(dates)
    last_date = max(dates)

    # The dataset is organised into consecutive 7-day periods.
    week_starts = []
    current = first_date

    while current <= last_date:
        week_starts.append(current)
        current += timedelta(days=7)

    print("\nTIFFINROCKET WEEKLY COMPLAINT REPORT")
    print("=" * 45)

    for week_start in week_starts:

        report = weekly_report(
            reviews,
            week_start.strftime("%Y-%m-%d")
        )

        print(
            f"\nWeek starting: {week_start}"
        )

        if not report:
            print("No negative complaints found.")
            continue

        for number, item in enumerate(report, start=1):

            print(f"\n{number}. {item['theme']}")
            print(f"   Complaints: {item['count']}")
            print(f"   Example: {item['example']}")

        print("-" * 45)


if __name__ == "__main__":
    main()
