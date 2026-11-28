# model-calibration-lab
Assessing and improving the probability outputs of classifiers using Platt scaling and Isotonic regression
1. Problem Statement
A classifier outputs probabilities. The task of this lab is to:
•	assess the calibration of the classifier,
•	apply Platt scaling and Isotonic regression, and
•	measure the calibration improvement quantitatively.
2. Introduction
A classifier is well calibrated when its predicted probabilities match real frequencies. If a model assigns a probability of 0.8 to a group of 100 samples, then about 80 of them should truly belong to the positive class. Many popular models are not calibrated. Naive Bayes, for example, tends to be over-confident because it assumes the features are independent, while Random Forest is often under-confident near 0 and 1 because it averages many trees.
Calibration is different from accuracy. Accuracy only checks whether the predicted class is right; calibration checks whether the stated confidence can be trusted. This matters whenever the probability itself is used to make a decision, for example in medical screening, spam filtering or credit risk.
3. Methodology
3.1 Datasets
Eight binary-classification datasets from the UCI Machine Learning Repository and Kaggle were used (Table 1). The datasets cover medical, text, financial and biological problems and range from about 300 to 45,000 rows, which makes it possible to see how data size affects calibration.
Table 1. Datasets used
Dataset	Source	Rows	Features	Target (class 1)	Class counts (0 / 1)	Test size
Heart Attack	Kaggle / UCI (heart)	303	13	target (1)	138 / 165	61
Breast Cancer	UCI Breast Cancer Wisconsin	569	30	diagnosis (M = malignant)	357 / 212	114
Spambase	UCI Spambase	4601	57	class (1 = spam)	2788 / 1813	921
Loan	Kaggle (loan data)	45,000	13	previous_loan_defaults_on_file (Yes)	9869 / 10131	4000
Mushrooms	UCI Mushroom	8124	21	class (p = poisonous)	4208 / 3916	1625
Hearing Test	Kaggle (hearing test)	5000	2	test_result (1)	2000 / 3000	1000
CBC Patient	Kaggle (CBC data)	596	17	CBC Result (Abnormal)	366 / 230	120
Heart Failure	UCI Heart Failure	299	12	DEATH_EVENT (1)	203 / 96	60
3.2 Preprocessing
The same automatic pipeline was applied to every dataset:
•	The target (output) column was detected automatically and its two values were converted to 0 and 1 (for example yes/no, M/B or 1/2). The value treated as class 1 is listed in Table 1.
•	Identifier and constant columns were removed; missing values in numeric columns were filled with the median and in categorical columns with the most frequent value.
•	Categorical columns were one-hot encoded.
•	The Loan dataset was randomly reduced from 45,000 to 20,000 rows to keep the run time short.
3.3 Data split
Each dataset was split with stratification into 60% training, 20% calibration and 20% test data (random seed 42). The classifier was trained on the training part only. The calibration methods were fitted on the separate calibration part, because the classifier is already over-fitted to its own training data. All reported results use the test part only, which neither the classifier nor the calibrators had seen.
3.4 Classifiers
Two classifiers whose probabilities are known to be imperfect were used: Gaussian Naive Bayes and Random Forest (200 trees).
3.5 Calibration methods
•	Platt scaling: fits a logistic (sigmoid) function to the classifier's output score. It has only two parameters, so it is stable on small data, but it can only correct sigmoid-shaped distortions.
•	Isotonic regression: fits a non-parametric, monotonically increasing step function. It is more flexible, but it needs more data and can over-fit when the calibration set is small.
3.6 Evaluation metrics
•	Reliability diagram: plots predicted probability against the observed fraction of positives; a perfectly calibrated model lies on the diagonal.
•	Expected Calibration Error (ECE): the weighted average gap between predicted probability and observed frequency over 10 probability bins. Lower is better.
•	Brier score: the mean squared error between predicted probability and the true label. Lower is better.
•	Log loss: penalises confident wrong predictions heavily. Lower is better.
•	Accuracy and AUC: used to check that calibration does not damage the classifier itself (accuracy uses a 0.5 threshold).
•	Improvement (%): (metric before − metric after) / metric before × 100. A positive value means the calibration improved the metric; a negative value means it became worse.
4. Results
Table 2 shows the ECE before and after calibration for every dataset and model, together with the best method and the percentage improvement of the best method. The lowest ECE in each row is highlighted. The complete set of metrics (Brier score, log loss, ECE, AUC and accuracy) is given in Appendix A.
Table 2. ECE on the test set before and after calibration (lower is better)
Dataset	Model	Acc. (%)	ECE Uncal.	ECE Platt	ECE Isotonic	Best method	ECE gain
Heart Attack	Naive Bayes	85.2	0.1114	0.1206	0.1079	Isotonic	3.1%
	Random Forest	88.5	0.1147	0.1205	0.0866	Isotonic	24.5%
Breast Cancer	Naive Bayes	93.0	0.0594	0.0476	0.0197	Isotonic	66.8%
	Random Forest	98.2	0.0683	0.0407	0.0464	Platt scaling	40.5%
Spambase	Naive Bayes	82.4	0.1751	0.0204	0.0138	Isotonic	92.1%
	Random Forest	94.2	0.0466	0.0270	0.0205	Isotonic	55.9%
Loan	Naive Bayes	57.4	0.1173	0.0781	0.0230	Isotonic	80.4%
	Random Forest	72.7	0.0246	0.0261	0.0103	Isotonic	58.3%
Mushrooms	Naive Bayes	94.3	0.0542	0.0178	0.0025	Isotonic	95.4%
	Random Forest	100.0	0.0004	0.0000	0.0000	Platt scaling	98.5%
Hearing Test	Naive Bayes	91.7	0.0394	0.0213	0.0248	Platt scaling	45.8%
	Random Forest	88.7	0.0588	0.0245	0.0280	Platt scaling	58.3%
CBC Patient	Naive Bayes	82.5	0.1546	0.1277	0.0572	Isotonic	63.0%
	Random Forest	96.7	0.1028	0.0388	0.0198	Isotonic	80.7%
Heart Failure	Naive Bayes	81.7	0.1626	0.1128	0.1579	Platt scaling	30.6%
	Random Forest	90.0	0.0972	0.1129	0.1153	None	0.0%

 
Figure 1. ECE of Gaussian Naive Bayes on each dataset, before and after calibration.
 
Figure 2. ECE of Random Forest on each dataset, before and after calibration.
4.1 Summary of the results
•	In 15 of the 16 dataset-and-model combinations, at least one calibration method lowered the ECE. Isotonic regression gave the lowest ECE in 10 combinations, Platt scaling in 5, and in 1 combination (Random Forest on Heart Failure) neither method helped.
•	The best method reduced ECE by 55.9% on average (median 58.3%). If the Mushrooms Random Forest case is excluded, because its ECE was already almost zero, the average is 53.0% (median 58.3%).
•	The largest gains were for Naive Bayes: ECE on Spambase fell from 0.1751 to 0.0138 (92.1% better) and its log loss from 2.3055 to 0.2894. On Mushrooms ECE fell from 0.0542 to 0.0025 (95.4% better). This confirms that Naive Bayes probabilities are strongly over-confident.
•	Random Forest was already better calibrated on large datasets (for example Loan, ECE 0.0246, and Mushrooms, ECE 0.0004), so the absolute gains were small there, although Isotonic regression still reduced the Loan ECE to 0.0103.
•	The AUC stayed identical after Platt scaling in every case, because it is a monotonic transformation that does not change the ranking of the samples. Isotonic regression changed AUC only slightly, because its step function creates ties.
5. Discussion
5.1 Small datasets
Calibration was least reliable on the two smallest datasets, Heart Attack (303 rows) and Heart Failure (299 rows), where the calibration and test sets contain only about 60 samples. On Heart Attack, Platt scaling made the ECE slightly worse for both models (0.1114 to 0.1206 for Naive Bayes, 0.1147 to 0.1205 for Random Forest), and Isotonic regression improved Naive Bayes by only 3.1%. On Heart Failure, both methods made the Random Forest worse (ECE 0.0972 to 0.1129 with Platt scaling and 0.1153 with Isotonic regression), and Isotonic regression raised its log loss from 0.3482 to 0.8459. With so few samples the ECE itself is a noisy estimate, and the fitted calibration curve is unstable. These results should therefore be interpreted with caution.
5.2 Platt scaling versus Isotonic regression
Isotonic regression usually reached the lowest ECE on the medium and large datasets (Spambase, Loan, Mushrooms, CBC Patient), where there are enough calibration samples to learn a flexible curve. Platt scaling was better or more stable on Hearing Test, where the distortion is close to a sigmoid, and for Random Forest on Breast Cancer. Isotonic regression increased the log loss in 5 cases (Heart Attack with both models, Breast Cancer and CBC Patient with Random Forest, and Heart Failure with Random Forest) even when the ECE improved, because its step function can output probabilities of exactly 0 or 1 that are heavily penalised when wrong. Platt scaling increased the log loss in 2 cases. In general, a single metric does not tell the whole story, so ECE, Brier score and log loss should be read together.
5.3 Effect on accuracy
For Random Forest the accuracy changed very little, as expected. For Naive Bayes it sometimes changed by several points: it rose from 82.4% to 89.7% on Spambase (Isotonic), from 82.5% to 90.0% on CBC Patient (Isotonic), from 94.3% to 99.7% on Mushrooms (Isotonic), and from 57.4% to about 61% on Loan; on Heart Failure it fell from 81.7% to 75.0% (Isotonic). Accuracy is measured with a fixed 0.5 threshold, and calibration moves the probabilities around that threshold, so some samples switch class. Calibration is therefore not guaranteed to leave accuracy unchanged, although its main purpose is to make the probabilities trustworthy.
5.4 Mushrooms dataset
The Random Forest reached 100% accuracy on the Mushrooms dataset, so its probabilities were already almost perfect (ECE 0.0004). The 98.5% improvement shown for this case is a change from a tiny value to zero and should not be interpreted as a real gain.
6. Conclusion
In this lab the calibration of Gaussian Naive Bayes and Random Forest classifiers was measured on eight datasets, and Platt scaling and Isotonic regression were applied to improve it. Both methods reduced the Expected Calibration Error in most cases, by about 56% on average for the best method, and the gains were largest for Naive Bayes, which was strongly over-confident. Isotonic regression was the best method most often (10 of 16 cases) but needs a reasonably large calibration set; on the two datasets with about 300 rows, calibration gave little or no benefit and sometimes made the result worse, where the simpler Platt scaling was safer. The ranking ability of the models (AUC) was preserved, while accuracy remained stable for Random Forest and changed by a few points for Naive Bayes. Overall, calibration is an inexpensive step that makes predicted probabilities more reliable, but it should be fitted on a separate calibration set and checked on unseen data.
7. Limitations
•	A single random split (seed 42) was used, so the numbers would change somewhat with a different split, especially on the small datasets.
•	Only two classifiers and two calibration methods were tested, and the ECE uses 10 equal-width bins.
•	The target column and the class treated as 1 were chosen automatically for each dataset; swapping the class labels would change the individual numbers slightly but not the overall conclusions.
8. Reproducibility
All results were produced with a single Python notebook (Calibration_Lab_Auto_Colab.ipynb) that asks for the CSV files, detects the target column automatically, and generates the tables, reliability diagrams, probability histograms and metric charts for each dataset. The notebook, the saved result tables and the reliability diagrams are available in the GitHub repository for this lab.
Appendix A. Complete metrics on the test set
Lower Brier score, log loss and ECE are better. AUC and accuracy are shown to confirm that the classifier itself is not damaged by calibration.
Dataset	Model	Method	Brier	Log loss	ECE	AUC	Accuracy
Heart Attack	Naive Bayes	Uncalibrated	0.1149	0.4198	0.1114	0.9210	85.3%
		Platt scaling	0.1178	0.3866	0.1206	0.9210	85.3%
		Isotonic	0.1259	0.5485	0.1079	0.9015	85.3%
	Random Forest	Uncalibrated	0.0999	0.3266	0.1147	0.9432	88.5%
		Platt scaling	0.1042	0.3465	0.1205	0.9432	88.5%
		Isotonic	0.1075	0.3299	0.0866	0.9248	88.5%
Breast Cancer	Naive Bayes	Uncalibrated	0.0561	0.2931	0.0594	0.9940	93.0%
		Platt scaling	0.0348	0.1202	0.0476	0.9940	94.7%
		Isotonic	0.0359	0.1033	0.0197	0.9914	94.7%
	Random Forest	Uncalibrated	0.0296	0.1177	0.0683	0.9937	98.3%
		Platt scaling	0.0244	0.0887	0.0407	0.9937	98.3%
		Isotonic	0.0279	0.1805	0.0464	0.9861	98.3%
Spambase	Naive Bayes	Uncalibrated	0.1749	2.3055	0.1751	0.8573	82.4%
		Platt scaling	0.1276	0.4044	0.0204	0.8573	83.2%
		Isotonic	0.0827	0.2894	0.0138	0.9331	89.7%
	Random Forest	Uncalibrated	0.0444	0.1776	0.0466	0.9840	94.3%
		Platt scaling	0.0411	0.1608	0.0270	0.9840	94.7%
		Isotonic	0.0417	0.1489	0.0205	0.9835	94.3%
Loan	Naive Bayes	Uncalibrated	0.2510	0.7327	0.1173	0.6399	57.4%
		Platt scaling	0.2424	0.6844	0.0781	0.6399	61.0%
		Isotonic	0.2345	0.6612	0.0230	0.6403	60.9%
	Random Forest	Uncalibrated	0.1693	0.4896	0.0246	0.7934	72.7%
		Platt scaling	0.1694	0.4892	0.0261	0.7934	72.7%
		Isotonic	0.1686	0.4837	0.0103	0.7912	73.2%
Mushrooms	Naive Bayes	Uncalibrated	0.0510	0.3753	0.0542	0.9947	94.3%
		Platt scaling	0.0138	0.0594	0.0178	0.9947	98.4%
		Isotonic	0.0031	0.0201	0.0025	0.9970	99.7%
	Random Forest	Uncalibrated	0.0000	0.0004	0.0004	1.0000	100.0%
		Platt scaling	0.0000	0.0000	0.0000	1.0000	100.0%
		Isotonic	0.0000	0.0000	0.0000	1.0000	100.0%
Hearing Test	Naive Bayes	Uncalibrated	0.0652	0.2326	0.0394	0.9691	91.7%
		Platt scaling	0.0629	0.2120	0.0213	0.9691	92.4%
		Isotonic	0.0643	0.2149	0.0248	0.9676	91.2%
	Random Forest	Uncalibrated	0.0818	0.4028	0.0588	0.9508	88.7%
		Platt scaling	0.0748	0.2646	0.0245	0.9508	89.9%
		Isotonic	0.0752	0.2588	0.0280	0.9457	89.4%
CBC Patient	Naive Bayes	Uncalibrated	0.1464	0.6858	0.1546	0.9430	82.5%
		Platt scaling	0.1227	0.3928	0.1277	0.9430	81.7%
		Isotonic	0.0766	0.3407	0.0572	0.9427	90.0%
	Random Forest	Uncalibrated	0.0301	0.1419	0.1028	0.9991	96.7%
		Platt scaling	0.0180	0.0706	0.0388	0.9991	98.3%
		Isotonic	0.0178	0.1600	0.0198	0.9875	98.3%
Heart Failure	Naive Bayes	Uncalibrated	0.1632	0.6869	0.1626	0.8408	81.7%
		Platt scaling	0.1593	0.5978	0.1128	0.8408	80.0%
		Isotonic	0.1671	0.6653	0.1579	0.8293	75.0%
	Random Forest	Uncalibrated	0.1037	0.3482	0.0972	0.9050	90.0%
		Platt scaling	0.1006	0.3719	0.1129	0.9050	90.0%
		Isotonic	0.0998	0.8459	0.1153	0.8883	90.0%

