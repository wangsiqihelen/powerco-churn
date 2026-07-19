"""Reusable descriptive summaries used by the exploratory notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def dataset_overview(client: pd.DataFrame, price: pd.DataFrame) -> pd.DataFrame:
    price_dates = pd.to_datetime(price["price_date"], errors="raise")
    return pd.DataFrame(
        [
            {
                "dataset": "client_data",
                "rows": len(client),
                "columns": len(client.columns),
                "unique_customers": client["id"].nunique(),
                "duplicate_rows": int(client.duplicated().sum()),
                "date_start": pd.to_datetime(client["date_activ"]).min().date(),
                "date_end": pd.to_datetime(client["date_end"]).max().date(),
            },
            {
                "dataset": "price_data",
                "rows": len(price),
                "columns": len(price.columns),
                "unique_customers": price["id"].nunique(),
                "duplicate_rows": int(price.duplicated().sum()),
                "date_start": price_dates.min().date(),
                "date_end": price_dates.max().date(),
            },
        ]
    )


def missingness_summary(frame: pd.DataFrame) -> pd.DataFrame:
    missing = frame.isna().sum()
    literal_missing = frame.astype("string").eq("MISSING").sum()
    output = pd.DataFrame(
        {
            "column": frame.columns,
            "null_count": missing.to_numpy(),
            "null_rate": (missing / len(frame)).to_numpy(),
            "literal_missing_count": literal_missing.to_numpy(),
        }
    )
    return output.loc[
        output["null_count"].gt(0) | output["literal_missing_count"].gt(0)
    ].reset_index(drop=True)


def categorical_churn_summary(
    frame: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    rows = []
    for column in columns:
        grouped = (
            frame.assign(_category=frame[column].astype("string").fillna("NULL"))
            .groupby("_category", dropna=False)["churn"]
            .agg(customers="size", churners="sum", churn_rate="mean")
            .reset_index()
            .rename(columns={"_category": "category"})
        )
        grouped.insert(0, "feature", column)
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def numeric_churn_summary(
    frame: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    rows = []
    for column in columns:
        grouped = frame.groupby("churn")[column].agg(
            customers="size",
            mean="mean",
            median="median",
            p25=lambda values: values.quantile(0.25),
            p75=lambda values: values.quantile(0.75),
        )
        grouped.insert(0, "feature", column)
        rows.append(grouped.reset_index())
    return pd.concat(rows, ignore_index=True)


def spearman_churn_associations(
    frame: pd.DataFrame, target: str = "churn"
) -> pd.DataFrame:
    numeric = frame.select_dtypes(include="number")
    if target not in numeric:
        raise ValueError(f"{target} must be numeric and present in the frame")
    correlations = numeric.drop(columns=target).corrwith(numeric[target], method="spearman")
    output = correlations.dropna().rename("spearman").reset_index(name="spearman")
    output = output.rename(columns={"index": "feature"})
    output["absolute_association"] = output["spearman"].abs()
    return output.sort_values("absolute_association", ascending=False).reset_index(drop=True)


def price_zero_share(price: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in price.columns
        if column.startswith("price_") and column != "price_date"
    ]
    output = price[columns].eq(0).mean().rename("zero_share").reset_index(name="zero_share")
    output = output.rename(columns={"index": "feature"})
    return output.sort_values("zero_share", ascending=False).reset_index(drop=True)


def monthly_price_summary(price: pd.DataFrame) -> pd.DataFrame:
    frame = price.copy()
    frame["price_date"] = pd.to_datetime(frame["price_date"], errors="raise")
    columns = [
        column
        for column in frame.columns
        if column.startswith("price_") and column != "price_date"
    ]
    output = frame.groupby("price_date", as_index=False)[columns].mean()
    output["month"] = output["price_date"].dt.month
    return output
