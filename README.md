
# Mini-Project: Customer Purchase Prediction & Segmentation

## What I Did
I worked with a retail dataset of 150 customers to answer 4 business questions:
1. How much revenue will a customer bring next month? (Regression)
2. Will a customer buy next month? (Classification)
3. What groups / segments do customers fall into? (Clustering)
4. What tier is a customer — Low / Medium / High? (KNN Classification)

Tools: Python, pandas, scikit-learn, matplotlib, Google Colab

## Dataset
- File: `retail_revenue_project.csv`
- Shape: 150 customers, 7 features
- Features: `age`, `annual_income_eur`, `visits_per_month`, `web_time_min_per_month`, `loyalty_points`, `past_purchases`, `avg_basket_eur`
- Train / Test: 112 train, 38 test (75% / 25%, random_state=42)
- 67 customers (44.7%) spent 0€ next month, 83 customers (55.3%) spent something
- Revenue range: 0€ to ~260€, with a big spike at 0€

---

## Revenue Prediction — How Much Will They Spend?

Goal: Predict `revenue_next_month_eur` (a number).

| Model | MAE |
| :--- | :--- |
| Decision Tree Regressor (max_depth=4) | 52.23 € |
| Random Forest Regressor (100 trees) | 44.03 € |

**Result:** Random Forest was better by 8.20 €, about 15.7% better. On average Forest is off by 44€, Tree is off by 52€.

Feature Importance (Random Forest for Revenue):
- `avg_basket_eur`: 0.207 — most important
- `visits_per_month`: 0.098 — least important

**What this means:** How much a customer spends per basket tells us most about next month's revenue.

Tuning:
- Tree depth 4: 52.23 €, Tree depth 8: 48.02 €
- Forest 10 trees: 47.18 €, Forest 100 trees: 44.03 €, Forest 200 trees: 44.44 €
- 100 trees was best. More trees helped from 10 to 100, but 200 did not help more.

Comparison (first 10 test customers): Both models struggle with 0€ customers — e.g. Actual 0€, Forest predicted 85.92€ for one customer. That is the hardest part: guessing who will buy vs who won't.

Conclusion: Random Forest wins because it averages 100 trees, so it is more stable. But MAE of 44€ is still high because revenue is hard to predict, especially the 0€ vs non-zero split.

---

## Part 1 — Purchase Prediction: Will They Buy?

Goal: Predict `will_buy_next_month` (0 = Won't Buy, 1 = Will Buy).

| Model | Accuracy |
| :--- | :--- |
| Decision Tree Classifier (max_depth=4) | 63.2% (24 / 38 correct) |
| Random Forest Classifier (100 trees) | 65.8% (25 / 38 correct) |

**Result:** Random Forest performed slightly better than Decision Tree, by 1 more correct customer out of 38.

Feature Importance (Random Forest for Will Buy):
1. `annual_income_eur`: 0.226 (22.6%) — most important
2. `loyalty_points`: 0.158 (15.8%)
3. `age`: 0.132 (13.2%)
4. `web_time_min_per_month`: 0.129 (12.9%)
5. `past_purchases`: 0.128 (12.8%)
6. `avg_basket_eur`: 0.119 (11.9%)
7. `visits_per_month`: 0.109 (10.9%) — least important

**What this means:** Income and loyalty tell us most about whether a customer will buy. Visiting often alone doesn't mean buying. All features are close (22% to 10%), so the model needed all of them.

Note: For Revenue, `avg_basket_eur` was #1. For Will-Buy, it's only #6. How much you spend per basket doesn't tell if you will buy at all.

---

## Part 2 — Customer Segmentation (K-Means)

Goal: Find groups of similar customers without using a target. Used `annual_income_eur`, `visits_per_month`, `avg_basket_eur`, `loyalty_points`. Features were standardized with `StandardScaler` because K-Means uses distance.

K = 3 clusters:

| Cluster | Size | Income (€) | Visits / Month | Avg Basket (€) | Loyalty Points |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 47 | 69,369.66 | 5.49 | 41.81 | 1,832.89 |
| 1 | 52 | 54,107.35 | 10.27 | 34.98 | 689.42 |
| 2 | 51 | 33,117.00 | 7.49 | 26.24 | 1,520.82 |

**Descriptions:**

- **Cluster 0 (47) — High-Value VIPs:** Highest income, highest basket, highest loyalty, but fewest visits. Rich, loyal customers who spend a lot each time. Business: Keep them with VIP offers.
- **Cluster 1 (52) — Frequent Browsers:** Most visits, medium income and basket, lowest loyalty. They visit a lot but are not loyal. Business: Turn visits into loyalty with points / rewards.
- **Cluster 2 (51) — Budget Loyal Customers:** Lowest income and basket, high loyalty. Loyal despite low income, but spend little each time. Business: Small discounts / budget offers to increase basket size.

**Why this makes sense:** Income + basket go together (Cluster 0 high/high, Cluster 2 low/low), and loyalty separates Cluster 1 (low loyalty) from Cluster 2 (high loyalty) even though Cluster 1 earns more.

---

## Part 3 — Customer Tier Prediction (KNN)

Goal: Predict `customer_tier_3class` (Low / Medium / High) using the same 7 features. Used a Pipeline with `StandardScaler` + `KNeighborsClassifier` because KNN uses distance.

| K | Accuracy |
| :--- | :--- |
| K = 3 | 55.3% (21 / 38 correct) |
| K = 5 | 57.9% (22 / 38 correct) |
| K = 7 | 63.2% (24 / 38 correct) |

**Result:** Best K = 7 with 63.2% accuracy. K=3 was too noisy (only 3 neighbours), K=7 was smoother.

Confusion Matrix for Best K = 7:
- Low: 21 correct out of 24, 3 guessed as Medium
- Medium: 2 correct out of 7, 5 guessed as Low
- High: 1 correct out of 7, 6 guessed as Low

Classification Report for K=7:
- Low: Precision 0.66, Recall 0.88, Support 24
- Medium: Precision 0.40, Recall 0.29, Support 7
- High: Precision 1.00, Recall 0.14, Support 7

**What this means:**
- **Easiest tier = Low:** Recall 0.88, 21/24 correct. There are many Low customers, so KNN finds lots of Low neighbours.
- **Hardest tier = High:** Recall 0.14, only 1/7 correct. Even though Precision is 1.00 (the 1 time it predicted High, it was right), it almost never predicts High — it guesses Low instead.
- **Medium improved with K=7:** Recall went from 0.14 (K=5) to 0.29 (K=7) — 2/7 correct instead of 1/7.

---

## What I Learned
- Regression vs Classification: Revenue is a number (MAE), Will-Buy / Tier are labels (Accuracy).
- Random Forest beats a single Tree because it averages many trees and overfits less.
- K-Means and KNN need scaling, because they use distance. Tree / Forest don't need scaling.
- KNN: bigger K is smoother but can be too smooth. K=7 was best here.
- Feature importance changes with the question: Basket matters for Revenue, Income matters for Will-Buy.
- Imbalanced data is hard: Low tier had 24 examples, Medium / High only 7 each, so the model learned Low best.
- Order matters: Always run Imports → Load → Split → Model, top to bottom. Skipping a cell causes `NameError`.

## How to Run
1. Open the notebook in Google Colab
2. Upload `retail_revenue_project.csv`
3. Click `Runtime > Run All`
4. Run cells top to bottom: Imports → Load → EDA → Revenue → Part 1 → Part 2 → Part 3
