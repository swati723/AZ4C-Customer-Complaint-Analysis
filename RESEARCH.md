# Research Comparison

## 1. Methods Compared

I compared two methods for classifying TiffinRocket customer reviews.

**1. Keyword Rules**

This method uses predefined keywords and conditions to identify the theme and sentiment of a review. For example, words such as "late" and "delayed" indicate late delivery, while "rude" indicates rude staff.

**2. Naive Bayes**

Naive Bayes is a machine learning algorithm. It learns patterns from labelled customer reviews and predicts the theme and sentiment of new reviews. I used TF-IDF to convert review text into numerical features and Multinomial Naive Bayes for classification.

## 2. Dataset and Evaluation

The dataset contained 600 labelled reviews. I divided them into training and testing data:

- Training data: 480 reviews (80%)
- Testing data: 120 reviews (20%)

Both methods were evaluated using the same held-out testing data. The testing reviews were not used to train the evaluated models.

## 3. Results

| Evaluation Metric | Keyword Rules | Naive Bayes |
|---|---:|---:|
| Theme Accuracy | 67.5% | 83.33% |
| Sentiment Accuracy | 55% | 83.33% |
| Prediction Time per 1,000 Reviews | 0.0096 seconds | 0.0726 seconds |

## 4. Result Analysis

Naive Bayes achieved higher accuracy than Keyword Rules for both theme and sentiment classification.

Keyword Rules were faster because they use predefined conditions and do not require model training. However, they may fail when customers express the same complaint using different words, spelling mistakes or Hinglish.

Naive Bayes required more prediction time, but it learned patterns from the labelled reviews and achieved better accuracy.

## 5. Cost Comparison

Both methods run locally using Python and free libraries. Neither method requires a paid API or subscription.

- **Keyword Rules:** No model training is required. Prediction is fast, with a measured time of approximately 0.0096 seconds per 1,000 reviews.
- **Naive Bayes:** Model training is required. Prediction takes approximately 0.0726 seconds per 1,000 reviews.
- **Money cost:** ₹0 direct software or API cost per 1,000 reviews for both methods. This excludes electricity and computer hardware costs.

The reported times are prediction times, not model training times.

## 6. Use of the 900 Unlabelled Reviews

The dataset also contains 900 unlabelled reviews. I used the trained Naive Bayes models to predict their themes and sentiments.

The weekly reporting function uses existing labels when both labels are available. When labels are missing, it classifies the review using the trained models.

These predictions help identify common customer complaints and prepare weekly reports. However, predicted labels are not verified ground truth and may contain errors.

## 7. Conclusion

Based on the comparison, I selected Naive Bayes as the main classification method because it achieved higher theme and sentiment accuracy than Keyword Rules.

Although Keyword Rules were faster, Naive Bayes provided better classification accuracy. It is therefore more suitable for identifying customer complaint themes and sentiments in this project.