import pandas as pd
from preprocessing import preprocess_data
from train import train_logistic_model
from train import train_xgb_model
from evaluate import evaluate_model
from evaluate import print_top_logreg_coefficients

def main():
    df = pd.read_csv("data/cs-training.csv", index_col=0)

    print("Original missing values:\n", df.isnull().sum())

    df = preprocess_data(df)

    print("\nAfter preprocessing:\n", df.isnull().sum())

    print(df.describe(percentiles=[0.01, 0.5, 0.99]).T)

    cols_to_check = [
        "RevolvingUtilizationOfUnsecuredLines",
        "DebtRatio",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]

    print("\nMax values after capping:")
    print(df[cols_to_check].max())
    print("\nAge min/max:", df["age"].min(), df["age"].max())

    pipe, X_test, y_test, y_pred_proba = train_logistic_model(df)

    evaluate_model(y_test, y_pred_proba, model_name="LogReg", threshold=0.5)
    evaluate_model(y_test, y_pred_proba, model_name="LogReg", threshold=0.2)

    xgb_model, X_test_xgb, y_test_xgb, y_pred_proba_xgb = train_xgb_model(df)

    evaluate_model(y_test_xgb, y_pred_proba_xgb, model_name="XGBoost", threshold=0.5)

    print_top_logreg_coefficients(pipe, X_test.columns, top_n=10)

if __name__ == "__main__":
    main()
