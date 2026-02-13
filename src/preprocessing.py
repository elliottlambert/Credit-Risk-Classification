import pandas as pd

def cap_outliers(series: pd.Series, upper: float) -> pd.Series:
    return series.clip(upper=upper)

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop impossible ages
    df = df[df["age"] > 0].copy()

    # Missing indicators
    df["IncomeMissing"] = df["MonthlyIncome"].isna().astype(int)

    # Median imputation
    median_income = df["MonthlyIncome"].median()
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(median_income)

    median_dependents = df["NumberOfDependents"].median()
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(median_dependents)

    # Winsorise/cap outliers using 99th percentile thresholds (computed on current df)
    util_cap = df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
    debt_cap = df["DebtRatio"].quantile(0.99)

    df["RevolvingUtilizationOfUnsecuredLines"] = cap_outliers(
        df["RevolvingUtilizationOfUnsecuredLines"], util_cap
    )
    df["DebtRatio"] = cap_outliers(df["DebtRatio"], debt_cap)

    # Cap delinquency counts (98 is clearly anomalous here)
    df["NumberOfTime30-59DaysPastDueNotWorse"] = df["NumberOfTime30-59DaysPastDueNotWorse"].clip(upper=10)
    df["NumberOfTimes90DaysLate"] = df["NumberOfTimes90DaysLate"].clip(upper=10)
    df["NumberOfTime60-89DaysPastDueNotWorse"] = df["NumberOfTime60-89DaysPastDueNotWorse"].clip(upper=10)

    return df
