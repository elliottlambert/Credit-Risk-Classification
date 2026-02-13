Credit Risk Classification – Probability of Default Modelling

1. Project Overview

This project implements a probability-of-default (PD) model to estimate borrower credit risk using structured financial data. The objective is to classify borrowers based on the likelihood that they will experience serious delinquency within a two-year horizon.

This is framed as a binary classification problem.

    Input: Borrower financial and behavioural features
    Output: Estimated probability of default

The project demonstrates a complete financial modelling workflow including data cleaning, outlier treatment, class imbalance handling, model comparison, and business-focused evaluation.

2. Business Context

Credit risk refers to the risk that a borrower fails to meet repayment obligations. Financial institutions estimate Probability of Default (PD) before approving loans.

PD is used alongside Loss Given Default (LGD) and Exposure at Default (EAD) to estimate expected loss.

    Expected Loss = PD multiplied by LGD multiplied by EAD.

Accurate PD estimation enables banks to approve or reject credit applications, adjust pricing such as interest rates, allocate regulatory capital, and manage portfolio risk.

This project replicates a simplified version of a credit risk modelling workflow typically used in banking environments.

3. Dataset

The dataset contains 150,000 borrower records with 11 structured financial features including revolving credit utilisation, age, monthly income, debt ratio, past delinquency counts for 30 to 59 days, 60 to 89 days, and 90 plus days late, number of open credit lines, real estate loan count, and number of dependents.

Target variable:

    SeriousDlqin2yrs
    Value 1 indicates serious delinquency within two years.
    Value 0 indicates no delinquency.

The default rate in the dataset is 6.7 percent, reflecting realistic class imbalance typical in unsecured lending portfolios.

4. Data Preprocessing

The following preprocessing steps were implemented.

Invalid ages were removed by enforcing an age greater than zero constraint.

MonthlyIncome missing values were handled using median imputation and an additional missing-value indicator variable was created.

NumberOfDependents missing values were filled using median imputation.

Outlier treatment was applied. Revolving utilisation was capped at the 99th percentile. Debt ratio was capped at the 99th percentile. Delinquency counts were capped to remove anomalous encoded values such as 98.

Features were standardised using StandardScaler to ensure logistic regression stability.

These steps mirror practical techniques used in credit risk modelling to ensure model stability and interpretability.

5. Models Implemented

Logistic Regression was implemented as the baseline model. Features were standardised and class imbalance was handled using class_weight set to balanced. The logistic regression model achieved a ROC-AUC of 0.8591.

Logistic regression remains widely used in regulated credit environments due to transparency and interpretability.

Gradient Boosted Trees using XGBoost were also implemented with conservative depth and learning parameters. The XGBoost model achieved a ROC-AUC of 0.8696.

While XGBoost achieved a modest improvement in ranking performance, it reduces interpretability relative to logistic regression.

6. Model Evaluation

The primary evaluation metric used was ROC-AUC because the dataset is imbalanced and overall accuracy would be misleading.

For logistic regression at a threshold of 0.5, recall for defaulters was 75 percent and precision was 22 percent.

At a threshold of 0.2, recall increased to 96 percent but overall accuracy decreased significantly. This demonstrates that threshold selection materially impacts portfolio composition and false-negative rates.

In credit risk, missing defaulters is typically more costly than incorrectly rejecting low-risk borrowers. Therefore threshold calibration is an important business decision.

For XGBoost at a threshold of 0.5, recall for defaulters was 20 percent and precision was 58 percent. Although XGBoost achieved slightly higher ROC-AUC, it was more conservative at standard thresholds and failed to detect a larger proportion of default events.

This highlights the importance of aligning model selection and threshold choice with business objectives rather than optimising a single performance metric.

7. Key Risk Drivers

Logistic regression coefficient analysis using standardised features indicates that revolving credit utilisation and delinquency history are the strongest predictors of default. Higher age and higher monthly income are associated with reduced default probability.

These findings are consistent with established credit risk theory and behavioural lending patterns.

8. Model Persistence

Trained models are serialised using joblib and stored in the models directory. This enables reproducibility and potential deployment workflows.

9. Repository Structure

The src directory contains preprocessing, training, and evaluation scripts. The data directory contains the raw dataset. The results directory contains ROC curves and confusion matrices. The models directory contains serialised trained models. The requirements.txt file defines the Python dependencies.

10. Reproducibility

To run the project, create and activate a virtual environment, install dependencies using pip install -r requirements.txt, and run python src/main.py. Results and plots will be saved to the results directory.

11. Summary

This project demonstrates structured financial data preprocessing, probability-of-default modelling, class imbalance handling, model comparison between linear and boosted approaches, threshold trade-off analysis, risk driver interpretation, and reproducible model packaging.

The focus is on financial modelling discipline and business-aligned evaluation rather than hyperparameter optimisation.