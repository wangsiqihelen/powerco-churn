"""Raw-data validation and deterministic customer-level feature engineering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from powerco_churn.feature_candidates import (
    CANDIDATE_FEATURE_GROUPS,
    build_candidate_feature_groups,
    combine_candidate_groups,
)

SNAPSHOT_DATE = pd.Timestamp("2016-01-01")
PRODUCTION_FEATURE_GROUPS: list[str] = []
DATE_COLUMNS = ["date_activ", "date_end", "date_modif_prod", "date_renewal"]
PRICE_COLUMNS = [
    "price_off_peak_var",
    "price_peak_var",
    "price_mid_peak_var",
    "price_off_peak_fix",
    "price_peak_fix",
    "price_mid_peak_fix",
]
CLIENT_REQUIRED = {
    "id",
    "churn",
    "channel_sales",
    "origin_up",
    "has_gas",
    *DATE_COLUMNS,
}
PRICE_REQUIRED = {"id", "price_date", *PRICE_COLUMNS}


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_raw_data(client: pd.DataFrame, price: pd.DataFrame) -> dict[str, object]:
    """Validate input contracts while allowing incomplete monthly price histories."""
    _require_columns(client, CLIENT_REQUIRED, "client_data")
    _require_columns(price, PRICE_REQUIRED, "price_data")
    if client["id"].isna().any() or price["id"].isna().any():
        raise ValueError("Customer IDs may not be missing")
    if client["id"].duplicated().any():
        raise ValueError("client_data must contain exactly one row per customer")
    if not set(client["churn"].dropna().unique()).issubset({0, 1}):
        raise ValueError("churn must contain only 0 and 1")
    if client["churn"].isna().any():
        raise ValueError("churn may not be missing")

    parsed_dates = pd.to_datetime(price["price_date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("price_date contains invalid dates")
    duplicate_months = price.assign(price_date=parsed_dates).duplicated(["id", "price_date"])
    if duplicate_months.any():
        raise ValueError("price_data contains duplicate customer-month rows")
    missing_price_ids = sorted(set(client["id"]).difference(price["id"]))
    if missing_price_ids:
        raise ValueError(f"{len(missing_price_ids)} clients have no price history")

    counts = price.groupby("id").size()
    months = price.assign(price_date=parsed_dates).groupby("id")["price_date"]
    return {
        "client_rows": int(len(client)),
        "price_rows": int(len(price)),
        "client_ids": int(client["id"].nunique()),
        "price_ids": int(price["id"].nunique()),
        "churn_rate": float(client["churn"].mean()),
        "clients_with_fewer_than_12_price_months": int((counts < 12).sum()),
        "clients_missing_january": int(months.apply(lambda x: 1 not in set(x.dt.month)).sum()),
        "clients_missing_december": int(months.apply(lambda x: 12 not in set(x.dt.month)).sum()),
    }


def _period_aggregates(price: pd.DataFrame, months: int) -> pd.DataFrame:
    start = SNAPSHOT_DATE - pd.DateOffset(months=months)
    period = price.loc[(price["price_date"] >= start) & (price["price_date"] < SNAPSHOT_DATE)]
    grouped = period.groupby("id")[PRICE_COLUMNS].agg(["mean", "max", "std"])
    grouped.columns = [f"{column}_{stat}_{months}m" for column, stat in grouped.columns]
    return grouped


def _exact_month_deltas(price: pd.DataFrame) -> pd.DataFrame:
    """Return December minus January values only when both exact months exist."""
    selected = price.loc[price["price_date"].dt.year.eq(2015)].assign(
        price_month=lambda frame: frame["price_date"].dt.month
    )
    pieces: dict[str, pd.Series] = {}
    for column in PRICE_COLUMNS:
        monthly = selected.pivot(index="id", columns="price_month", values=column)
        january = monthly[1] if 1 in monthly else pd.Series(index=monthly.index, dtype=float)
        december = monthly[12] if 12 in monthly else pd.Series(index=monthly.index, dtype=float)
        pieces[f"{column}_dec_jan_delta"] = december - january
    return pd.DataFrame(pieces)


def build_features(
    client: pd.DataFrame,
    price: pd.DataFrame,
    production_feature_groups: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build one modeling row per client without fitting any learned transform."""
    selected_production_groups = (
        PRODUCTION_FEATURE_GROUPS
        if production_feature_groups is None
        else list(production_feature_groups)
    )
    metadata = validate_raw_data(client, price)
    clients = client.copy()
    prices = price.copy()
    prices["price_date"] = pd.to_datetime(prices["price_date"], errors="raise")

    for column in DATE_COLUMNS:
        clients[column] = pd.to_datetime(clients[column], errors="raise")
    clients["customer_tenure_days"] = (SNAPSHOT_DATE - clients["date_activ"]).dt.days
    clients["contract_remaining_days"] = (clients["date_end"] - SNAPSHOT_DATE).dt.days
    clients["contract_duration_days"] = (clients["date_end"] - clients["date_activ"]).dt.days
    clients["days_since_product_modification"] = (SNAPSHOT_DATE - clients["date_modif_prod"]).dt.days
    clients["days_since_renewal"] = (SNAPSHOT_DATE - clients["date_renewal"]).dt.days
    clients = clients.drop(columns=DATE_COLUMNS)

    price_features = pd.concat(
        [_period_aggregates(prices, months) for months in (12, 6, 3)] + [_exact_month_deltas(prices)],
        axis=1,
    )
    means = prices.loc[prices["price_date"].dt.year.eq(2015)].groupby("id")[PRICE_COLUMNS].mean()
    price_features["mean_var_off_peak_minus_peak"] = means["price_off_peak_var"] - means["price_peak_var"]
    price_features["mean_var_off_peak_minus_mid_peak"] = means["price_off_peak_var"] - means["price_mid_peak_var"]
    price_features["mean_var_mid_peak_minus_peak"] = means["price_mid_peak_var"] - means["price_peak_var"]
    price_features["mean_fix_off_peak_minus_peak"] = means["price_off_peak_fix"] - means["price_peak_fix"]
    price_features["mean_fix_off_peak_minus_mid_peak"] = means["price_off_peak_fix"] - means["price_mid_peak_fix"]
    price_features["mean_fix_mid_peak_minus_peak"] = means["price_mid_peak_fix"] - means["price_peak_fix"]

    output = clients.merge(price_features.reset_index(), on="id", how="left", validate="one_to_one")
    if selected_production_groups:
        production_groups = build_candidate_feature_groups(
            client,
            price,
            output,
            requested_groups=selected_production_groups,
        )
        output = combine_candidate_groups(
            output,
            production_groups,
            selected_production_groups,
        )
    if len(output) != len(client):
        raise AssertionError("Feature join changed customer cardinality")
    if output["id"].duplicated().any():
        raise AssertionError("Feature output contains duplicate customer IDs")
    metadata.update(
        {
            "feature_rows": int(len(output)),
            "feature_columns": int(len(output.columns)),
            "production_feature_groups": selected_production_groups,
            "production_candidate_columns": [
                column
                for group in selected_production_groups
                for column in CANDIDATE_FEATURE_GROUPS[group]
            ],
        }
    )
    return output, metadata


def build_dataset(
    client_path: Path,
    price_path: Path,
    output_path: Path,
    metadata_path: Path,
    production_feature_groups: list[str] | None = None,
) -> pd.DataFrame:
    client = pd.read_csv(client_path)
    price = pd.read_csv(price_path)
    features, metadata = build_features(
        client,
        price,
        production_feature_groups=production_feature_groups,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, default=Path("data/raw/client_data.csv"))
    parser.add_argument("--price", type=Path, default=Path("data/raw/price_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/modeling_data.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/data_metadata.json"))
    parser.add_argument(
        "--production-group",
        action="append",
        choices=sorted(CANDIDATE_FEATURE_GROUPS),
        dest="production_groups",
        help="Optional candidate group to include; repeat for multiple groups.",
    )
    args = parser.parse_args()
    frame = build_dataset(
        args.client,
        args.price,
        args.output,
        args.metadata,
        production_feature_groups=args.production_groups,
    )
    print(f"Wrote {len(frame):,} rows and {len(frame.columns):,} columns to {args.output}")


if __name__ == "__main__":
    main()
