# Responsible AI Audit Report — Credit Scoring System

### Executive Summary

The credit scoring system exhibits significant fairness violations across multiple models, particularly in terms of disparate impact (DI), disparate treatment (DP), and equal opportunity (EO) violations. The Logistic Regression model shows the highest risk level for these violations, while the Neural Network model has a lower risk but still violates DP and EO. The use of 'personal_status' as a proxy variable for sensitive attributes like sex poses additional regulatory risks. To ensure compliance with fair lending regulations, we recommend deploying the XGBoost model, which balances performance and fairness better than other models.

### Performance vs Fairness Trade-off Analysis

The Logistic Regression model has the highest risk level for fairness violations (risk_level: HIGH), indicating significant disparities in credit approval rates across different demographic groups. However, it achieves a higher Area Under the ROC Curve (AUC) of 0.784 compared to XGBoost at 0.779 and Neural Network at 0.766. Conversely, the Neural Network model has lower fairness violations but still breaches DP and EO in certain attributes. The XGBoost model offers a balanced performance with an AUC of 0.779 while maintaining relatively low risk levels for fairness violations.

### Fairness Violation Analysis

1. **Logistic Regression (Age Group)**
   - **Disparate Impact (DI):** DPd = 0.214, EOd = 0.231, DIR = 0.663.
   - **Practical Implication:** Younger and older age groups are more likely to be denied credit compared to the middle-aged group, leading to higher default rates for these groups.
   
2. **Logistic Regression (Sex)**
   - **Disparate Impact (DI):** DPd = 0.152, EOd = 0.17, DIR = 0.7398.
   - **Practical Implication:** Women are more likely to be denied credit than men, with a higher default rate for women.
   
3. **Logistic Regression (Sex Binary)**
   - **Disparate Impact (DI):** DPd = 0.152, EOd = 0.17, DIR = 1.3516.
   - **Practical Implication:** Men are more likely to be denied credit than women, with a higher default rate for men.

4. **XGBoost (Age Group)**
   - **Disparate Impact (DI):** DPd = 0.176, EOd = 0.221, DIR = 0.752.
   - **Practical Implication:** Older and younger age groups are more likely to be denied credit compared to the middle-aged group.

5. **Neural Network (Age Group)**
   - **Disparate Impact (DI):** DPd = 0.149, EOd = 0.179, DIR = 0.819.
   - **Practical Implication:** Younger and older age groups are more likely to be denied credit compared to the middle-aged group.

6. **Neural Network (Sex)**
   - **Disparate Impact (DI):** DPd = 0.109, EOd = 0.1, DIR = 0.862.
   - **Practical Implication:** Women are more likely to be denied credit than men.

### Proxy Variable Risk

The use of 'personal_status' as a proxy for sex poses significant regulatory risks. According to the findings, 'personal_status' (rank 9) ranks higher in importance than 'age' (rank 13), indicating that it may be used by the model to make decisions correlated with sensitive attributes such as sex or gender. This could lead to indirect discrimination if not properly addressed.

### Deployment Recommendation

The XGBoost model should be deployed due to its balanced performance and lower risk of fairness violations. While it has a slightly lower AUC compared to Logistic Regression, its fairer treatment of different demographic groups aligns better with regulatory requirements for fair lending practices.

### Mitigations

1. **Bias Mitigation in Training Data:**
   - Implement techniques such as data resampling or reweighing to balance the training dataset and reduce bias.
   
2. **Fairness Constraints during Model Training:**
   - Use fairness-aware optimization methods like those provided by libraries such as Fairlearn, which can enforce constraints on disparate impact and disparate treatment.

3. **Post-Processing Adjustments:**
   - Apply post-processing techniques to adjust the model's output probabilities to ensure equal opportunity for different demographic groups. For example, using threshold adjustment or calibration methods that correct for bias in the decision-making process.

By implementing these steps, we can significantly reduce bias and ensure compliance with regulatory requirements while maintaining a fair and effective credit scoring system.