# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

## Your Notes

### 1. How to Run the Project

Follow these steps to run the project on your computer:

1. Install Python 3.10 or newer.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Generate the review dataset using your invitation email:

   ```bash
   python data/generate.py --me khade8404@gmail.com
   ```

4. Run the weekly complaint report:

   ```bash
   python run_weekly_report.py
   ```

5. Run the tests to check the implementation:

   ```bash
   python -m pytest
   ```

### 2. Challenges Faced and How I Solved Them

- **Understanding customer reviews:** Reviews contain spelling mistakes, Hinglish words, emojis and different ways of expressing the same complaint. I used text cleaning and TF-IDF to help the model process review text.
- **Classifying themes and sentiments:** Identifying the correct complaint category and customer feeling was challenging. I trained separate Naive Bayes models for theme and sentiment classification.
- **Handling unlabelled reviews:** Only 600 reviews had existing labels. I used the trained models to predict labels for the remaining 900 reviews.
- **Generating weekly reports:** I implemented date filtering, negative complaint counting and sorting to display the top three complaint themes for each week.

### 3. Future Improvements

If I had more time, I would:

- Try other machine learning algorithms such as Logistic Regression and Support Vector Machines.
- Improve the classification of Hinglish, spelling mistakes and sarcastic reviews.
- Collect more labelled customer reviews to improve model performance.
- Improve accuracy when a review contains multiple complaints.
- Create a dashboard to display weekly complaint trends using charts and graphs.

### 4. Use of AI Tools

I used ChatGPT as a learning and development assistant during this project.

- I used it to understand the assignment requirements and plan the project.
- I received help with writing and understanding Python code for classification and weekly reports.
- I used it to understand errors, improve my implementation and prepare test cases.
- I also used it to compare Keyword Rules and Naive Bayes and document the research results.

I ran the code on my computer, checked the outputs, executed the tests and reviewed the implementation. I am responsible for understanding and submitting the final project.
