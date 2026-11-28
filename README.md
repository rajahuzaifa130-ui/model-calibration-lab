# Assessing and Improving the Probability Outputs of Classifiers Using Platt Scaling and Isotonic Regression

## 1. Problem Statement
A classifier outputs probabilities. The task of this lab is to:
* Assess the calibration of the classifier.
* Apply **Platt scaling** and **Isotonic regression**.
* Measure the calibration improvement quantitatively.

---

## 2. Introduction
A classifier is **well calibrated** when its predicted probabilities match real frequencies. For example, if a model assigns a probability of `0.8` to a group of 100 samples, roughly 80 of them should truly belong to the positive class.

Many popular models are not calibrated out of the box:
* **Naive Bayes** tends to be **over-confident** because it assumes features are independent.
* **Random Forest** is often **under-confident** near `0` and `1` because it averages predictions across many trees.

> **Calibration vs. Accuracy:** Accuracy only checks whether the predicted class is right; calibration checks whether the stated confidence can be trusted. This matters whenever the probability itself drives a decision, such as in medical screening, spam filtering, or credit risk.

---

## 3. Methodology

### 3.1 Datasets
Eight binary-classification datasets from the **UCI Machine Learning Repository** and **Kaggle** were used (Table 1). They span medical, text, financial, and biological domains and range from ~300 to 45,000 rows, allowing us to observe how dataset size affects calibration.

**Table 1. Datasets used**

| Dataset | Source | Rows | Features | Target (class 1) | Class counts (0 / 1) | Test size |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Heart Attack** | Kaggle / UCI (heart) | 303 | 13 | `target` (1) | 138 / 165 | 61 |
| **Breast Cancer** | UCI Breast Cancer Wisconsin | 569 | 30 | `diagnosis` (M = malignant) | 357 / 212 | 114 |
| **Spambase** | UCI Spambase | 4,601 | 57 | `class` (1 = spam) | 2,788 / 1,813 | 921 |
| **Loan** | Kaggle (loan data) | 45,000 | 13 | `previous_loan_defaults_on_file` (Yes) | 9,869 / 10,131 | 4,000 |
| **Mushrooms** | UCI Mushroom | 8,124 | 21 | `class` (p = poisonous) | 4,208 / 3,916 | 1,625 |
| **Hearing Test** | Kaggle (hearing test) | 5,000 | 2 | `test_result` (1) | 2,000 / 3,000 | 1,000 |
| **CBC Patient** | Kaggle (CBC data) | 596 | 17 | `CBC Result` (Abnormal) | 366 / 230 | 120 |
| **Heart Failure** | UCI Heart Failure | 299 | 12 | `DEATH_EVENT` (1) | 203 / 96 | 60 |

### 3.2 Preprocessing
The same automatic pipeline was applied to every dataset:
* **Target encoding:** The target column was detected automatically and converted to `0` and `1` (e.g., `yes/no`, `M/B`, or `1/2`). The positive class (`1`) is listed in Table 1.
* **Cleaning & imputation:** Identifier and constant columns were removed. Missing values in numeric columns were filled with the median, and categorical columns with the most frequent value.
* **Feature encoding:** Categorical columns were one-hot encoded.
* **Subsampling:** The **Loan** dataset was randomly reduced from 45,000 to 20,000 rows to keep runtime short.

### 3.3 Data Split
Each dataset was split with stratification (`random_state=42`) into:
* **60% Training:** Used strictly to train the base classifier.
* **20% Calibration:** Used to fit the calibration methods (preventing overfitting from the training set).
* **20% Test:** Held-out set used for all reported evaluation metrics.

### 3.4 Classifiers
Two classifiers with known probability distortions were evaluated:
1. **Gaussian Naive Bayes**
2. **Random Forest** (`n_estimators=200`)

### 3.5 Calibration Methods
* **Platt Scaling:** Fits a logistic (sigmoid) function to the classifier's output score. With only two parameters, it is stable on small datasets, though limited to correcting sigmoid-shaped distortions.
* **Isotonic Regression:** Fits a non-parametric, monotonically increasing step function. It is more flexible than Platt scaling, but requires more data and can overfit on small calibration sets.

### 3.6 Evaluation Metrics
* **Reliability Diagram:** Plots predicted probability against the observed fraction of positives (a perfectly calibrated model lies along the diagonal).
* **Expected Calibration Error (ECE):** Weighted average gap between predicted probability and observed frequency across 10 probability bins *(lower is better)*.
* **Brier Score:** Mean squared error between predicted probability and true label *(lower is better)*.
* **Log Loss:** Heavily penalizes confident wrong predictions *(lower is better)*.
* **Accuracy & AUC:** Tracked to ensure calibration does not degrade classification ranking or threshold performance (accuracy uses a `0.5` threshold).
* **Improvement (%):**
  $$\text{Improvement (\%)} = \frac{\text{Metric}_{\text{before}} - \text{Metric}_{\text{after}}}{\text{Metric}_{\text{before}}} \times 100$$

---

## 4. Results

Table 2 summarizes the ECE before and after calibration across all 16 dataset-model pairs. The complete metrics (Brier score, log loss, ECE, AUC, and accuracy) are provided in [Appendix A](#appendix-a-complete-metrics-on-the-test-set).

**Table 2. ECE on the test set before and after calibration (lower is better)**

| Dataset | Model | Acc. (%) | ECE Uncal. | ECE Platt | ECE Isotonic | Best Method | ECE Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Heart Attack** | Naive Bayes | 85.2 | 0.1114 | 0.1206 | **0.1079** | Isotonic | 3.1% |
| **Heart Attack** | Random Forest | 88.5 | 0.1147 | 0.1205 | **0.0866** | Isotonic | 24.5% |
| **Breast Cancer** | Naive Bayes | 93.0 | 0.0594 | 0.0476 | **0.0197** | Isotonic | 66.8% |
| **Breast Cancer** | Random Forest | 98.2 | 0.0683 | **0.0407** | 0.0464 | Platt scaling | 40.5% |
| **Spambase** | Naive Bayes | 82.4 | 0.1751 | 0.0204 | **0.0138** | Isotonic | 92.1% |
| **Spambase** | Random Forest | 94.2 | 0.0466 | 0.0270 | **0.0205** | Isotonic | 55.9% |
| **Loan** | Naive Bayes | 57.4 | 0.1173 | 0.0781 | **0.0230** | Isotonic | 80.4% |
| **Loan** | Random Forest | 72.7 | 0.0246 | 0.0261 | **0.0103** | Isotonic | 58.3% |
| **Mushrooms** | Naive Bayes | 94.3 | 0.0542 | 0.0178 | **0.0025** | Isotonic | 95.4% |
| **Mushrooms** | Random Forest | 100.0 | 0.0004 | **0.0000** | **0.0000** | Platt scaling | 98.5% |
| **Hearing Test** | Naive Bayes | 91.7 | 0.0394 | **0.0213** | 0.0248 | Platt scaling | 45.8% |
| **Hearing Test** | Random Forest | 88.7 | 0.0588 | **0.0245** | 0.0280 | Platt scaling | 58.3% |
| **CBC Patient** | Naive Bayes | 82.5 | 0.1546 | 0.1277 | **0.0572** | Isotonic | 63.0% |
| **CBC Patient** | Random Forest | 96.7 | 0.1028 | 0.0388 | **0.0198** | Isotonic | 80.7% |
| **Heart Failure** | Naive Bayes | 81.7 | 0.1626 | **0.1128** | 0.1579 | Platt scaling | 30.6% |
| **Heart Failure** | Random Forest | 90.0 | **0.0972** | 0.1129 | 0.1153 | None | 0.0% |

* **Figure 1.** *ECE of Gaussian Naive Bayes on each dataset, before and after calibration.*
* **Figure 2.** *ECE of Random Forest on each dataset, before and after calibration.*

### 4.1 Summary of Results
* **Overall effectiveness:** In **15 of the 16** combinations, at least one calibration method lowered ECE. Isotonic regression achieved the lowest ECE in **10 combinations**, Platt scaling in **5**, and neither helped on Random Forest for Heart Failure.
* **Average improvement:** The best method reduced ECE by **55.9% on average** (median **58.3%**). Excluding the near-zero Mushrooms Random Forest baseline, the average reduction is **53.0%** (median **58.3%**).
* **Largest gains on Naive Bayes:** On Spambase, Naive Bayes ECE dropped from `0.1751` to `0.0138` (**92.1% improvement**) and log loss fell from `2.3055` to `0.2894`. On Mushrooms, ECE fell from `0.0542` to `0.0025` (**95.4% improvement**), confirming strong initial over-confidence.
* **Random Forest behavior:** Already reasonably calibrated on larger datasets (e.g., Loan ECE `0.0246`, Mushrooms ECE `0.0004`), though Isotonic regression still cut Loan ECE to `0.0103`.
* **Ranking preservation:** **AUC** remained identical after Platt scaling in every case (as a strictly monotonic transformation) and shifted only slightly under Isotonic regression due to step-function ties.

---

## 5. Discussion

### 5.1 Small Datasets
Calibration was least reliable on the two smallest datasets—**Heart Attack** (303 rows) and **Heart Failure** (299 rows)—where calibration and test splits contain only ~60 samples:
* On **Heart Attack**, Platt scaling slightly worsened ECE for both models (`0.1114 → 0.1206` for Naive Bayes; `0.1147 → 0.1205` for Random Forest), and Isotonic regression improved Naive Bayes by only `3.1%`.
* On **Heart Failure**, both methods degraded Random Forest ECE (`0.0972 → 0.1129` Platt; `0.1153` Isotonic), and Isotonic regression spiked log loss from `0.3482` to `0.8459`. With very few samples, both the fitted curve and the binned ECE estimate become noisy.

### 5.2 Platt Scaling vs. Isotonic Regression
* **Isotonic regression** performed best on medium and large datasets (**Spambase**, **Loan**, **Mushrooms**, **CBC Patient**) where sample counts support fitting a flexible curve. However, it increased log loss in 5 cases because its step function can assign exact `0` or `1` probabilities that incur heavy penalties when wrong.
* **Platt scaling** proved more stable on **Hearing Test** (where distortion approximates a sigmoid) and Random Forest on **Breast Cancer**, increasing log loss in only 2 cases. Reading **ECE, Brier score, and log loss together** provides a fuller picture than any single metric.

### 5.3 Effect on Accuracy
Random Forest accuracy stayed virtually unchanged across experiments. For Naive Bayes, shifting probabilities across the `0.5` decision threshold altered accuracy noticeably:
* **Increases (Isotonic):** Spambase (`82.4% → 89.7%`), CBC Patient (`82.5% → 90.0%`), Mushrooms (`94.3% → 99.7%`), and Loan (`57.4% → ~61%`).
* **Decrease (Isotonic):** Heart Failure (`81.7% → 75.0%`).

### 5.4 Mushrooms Dataset Anomaly
Random Forest achieved **100% accuracy** on Mushrooms, leaving an uncalibrated ECE of `0.0004`. The reported `98.5%` gain reflects reducing an already negligible error to zero rather than a meaningful practical improvement.

---

## 6. Conclusion
Calibration of Gaussian Naive Bayes and Random Forest classifiers across eight datasets reduced Expected Calibration Error in 15 of 16 cases by an average of ~56%. Naive Bayes saw the greatest benefit due to its inherent over-confidence. While **Isotonic regression** won most frequently (10/16 cases), it requires sufficient calibration samples; on small datasets (~300 rows), simpler **Platt scaling** is safer. Overall, post-hoc calibration is a low-cost step that improves probability trustworthiness without harming ranking ability (AUC), provided it is fit on a dedicated validation split.

---

## 7. Limitations
* **Single split:** A single stratified split (`seed=42`) was used; metrics may vary across different random seeds, particularly on small datasets.
* **Scope:** Evaluation was restricted to two classifiers, two calibration methods, and 10 equal-width bins for ECE.
* **Automated target selection:** Positive class labels (`1`) were assigned automatically; inverting class labels would slightly alter individual numbers without changing overall conclusions.

---

## 8. Reproducibility
All results were produced via `Calibration_Lab_Auto_Colab.ipynb` (and `model_calibration_lab_auto.py`), which automatically detects target columns from input CSVs and generates all metric tables, reliability diagrams, probability histograms, and comparison charts.

---

## Appendix A. Complete Metrics on the Test Set
*Lower Brier score, log loss, and ECE are better. AUC and accuracy verify that classifier discrimination is preserved.*

| Dataset | Model | Method | Brier | Log Loss | ECE | AUC | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Heart Attack | Naive Bayes | Uncalibrated | 0.1149 | 0.4198 | 0.1114 | 0.9210 | 85.3% |
| | | Platt scaling | 0.1178 | 0.3866 | 0.1206 | 0.9210 | 85.3% |
| | | Isotonic | 0.1259 | 0.5485 | 0.1079 | 0.9015 | 85.3% |
| | Random Forest | Uncalibrated | 0.0999 | 0.3266 | 0.1147 | 0.9432 | 88.5% |
| | | Platt scaling | 0.1042 | 0.3465 | 0.1205 | 0.9432 | 88.5% |
| | | Isotonic | 0.1075 | 0.3299 | 0.0866 | 0.9248 | 88.5% |
| **Breast Cancer** | Naive Bayes | Uncalibrated | 0.0561 | 0.2931 | 0.0594 | 0.9940 | 93.0% |
| | | Platt scaling | 0.0348 | 0.1202 | 0.0476 | 0.9940 | 94.7% |
| | | Isotonic | 0.0359 | 0.1033 | 0.0197 | 0.9914 | 94.7% |
| | Random Forest | Uncalibrated | 0.0296 | 0.1177 | 0.0683 | 0.9937 | 98.3% |
| | | Platt scaling | 0.0244 | 0.0887 | 0.0407 | 0.9937 | 98.3% |
| | | Isotonic | 0.0279 | 0.1805 | 0.0464 | 0.9861 | 98.3% |
| **Spambase** | Naive Bayes | Uncalibrated | 0.1749 | 2.3055 | 0.1751 | 0.8573 | 82.4% |
| | | Platt scaling | 0.1276 | 0.4044 | 0.0204 | 0.8573 | 83.2% |
| | | Isotonic | 0.0827 | 0.2894 | 0.0138 | 0.9331 | 89.7% |
| | Random Forest | Uncalibrated | 0.0444 | 0.1776 | 0.0466 | 0.9840 | 94.3% |
| | | Platt scaling | 0.0411 | 0.1608 | 0.0270 | 0.9840 | 94.7% |
| | | Isotonic | 0.0417 | 0.1489 | 0.0205 | 0.9835 | 94.3% |
| **Loan** | Naive Bayes | Uncalibrated | 0.2510 | 0.7327 | 0.1173 | 0.6399 | 57.4% |
| | | Platt scaling | 0.2424 | 0.6844 | 0.0781 | 0.6399 | 61.0% |
| | | Isotonic | 0.2345 | 0.6612 | 0.0230 | 0.6403 | 60.9% |
| | Random Forest | Uncalibrated | 0.1693 | 0.4896 | 0.0246 | 0.7934 | 72.7% |
| | | Platt scaling | 0.1694 | 0.4892 | 0.0261 | 0.7934 | 72.7% |
| | | Isotonic | 0.1686 | 0.4837 | 0.0103 | 0.7912 | 73.2% |
| **Mushrooms** | Naive Bayes | Uncalibrated | 0.0510 | 0.3753 | 0.0542 | 0.9947 | 94.3% |
| | | Platt scaling | 0.0138 | 0.0594 | 0.0178 | 0.9947 | 98.4% |
| | | Isotonic | 0.0031 | 0.0201 | 0.0025 | 0.9970 | 99.7% |
| | Random Forest | Uncalibrated | 0.0000 | 0.0004 | 0.0004 | 1.0000 | 100.0% |
| | | Platt scaling | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 100.0% |
| | | Isotonic | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 100.0% |
| **Hearing Test** | Naive Bayes | Uncalibrated | 0.0652 | 0.2326 | 0.0394 | 0.9691 | 91.7% |
| | | Platt scaling | 0.0629 | 0.2120 | 0.0213 | 0.9691 | 92.4% |
| | | Isotonic | 0.0643 | 0.2149 | 0.0248 | 0.9676 | 91.2% |
| | Random Forest | Uncalibrated | 0.0818 | 0.4028 | 0.0588 | 0.9508 | 88.7% |
| | | Platt scaling | 0.0748 | 0.2646 | 0.0245 | 0.9508 | 89.9% |
| | | Isotonic | 0.0752 | 0.2588 | 0.0280 | 0.9457 | 89.4% |
| **CBC Patient** | Naive Bayes | Uncalibrated | 0.1464 | 0.6858 | 0.1546 | 0.9430 | 82.5% |
| | | Platt scaling | 0.1227 | 0.3928 | 0.1277 | 0.9430 | 81.7% |
| | | Isotonic | 0.0766 | 0.3407 | 0.0572 | 0.9427 | 90.0% |
| | Random Forest | Uncalibrated | 0.0301 | 0.1419 | 0.1028 | 0.9991 | 96.7% |
| | | Platt scaling | 0.0180 | 0.0706 | 0.0388 | 0.9991 | 98.3% |
| | | Isotonic | 0.0178 | 0.1600 | 0.0198 | 0.9875 | 98.3% |
| **Heart Failure** | Naive Bayes | Uncalibrated | 0.1632 | 0.6869 | 0.1626 | 0.8408 | 81.7% |
| | | Platt scaling | 0.1593 | 0.5978 | 0.1128 | 0.8408 | 80.0% |
| | | Isotonic | 0.1671 | 0.6653 | 0.1579 | 0.8293 | 75.0% |
| | Random Forest | Uncalibrated | 0.1037 | 0.3482 | 0.0972 | 0.9050 | 90.0% |
| | | Platt scaling | 0.1006 | 0.3719 | 0.1129 | 0.9050 | 90.0% |
| | | Isotonic | 0.0998 | 0.8459 | 0.1153 | 0.8883 | 90.0% |
