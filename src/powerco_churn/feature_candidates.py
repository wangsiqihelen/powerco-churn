"""Target-free candidate features evaluated before production promotion."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

VARIABLE_PRICE_COLUMNS = [
    "price_off_peak_var",
    "price_peak_var",
    "price_mid_peak_var",
]

CANDIDATE_FEATURE_GROUPS: Mapping[str, tuple[str, ...]] = {
    "margin_tenure": ("margin_per_tenure_year",),
    "price_trends": tuple(
        feature
        for column in VARIABLE_PRICE_COLUMNS
        for feature in (
            f"{column}_monthly_slope",
            f"{column}_post_aug_mean_minus_pre_aug_mean",
            f"{column}_mean_3m_minus_mean_12m",
        )
    ),
    "tariff_structure": (
        "tariff_structure",
        "active_variable_tariff_periods",
        "price_month_count",
        "has_complete_price_year",
    ),
    "event_timing": (
        "days_product_modification_after_renewal",
        "days_renewal_to_contract_end",
    ),
}


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _monthly_slope(price: pd.DataFrame, column: str) -> pd.Series:
    working = price[["id", "price_month", column]].dropna().copy()
    working["_x"] = working["price_month"].astype(float)
    working["_y"] = working[column].astype(float)
    working["_xy"] = working["_x"] * working["_y"]
    working["_x2"] = working["_x"] ** 2
    grouped = working.groupby("id").agg(
        count=("_y", "size"),
        sum_x=("_x", "sum"),
        sum_y=("_y", "sum"),
        sum_xy=("_xy", "sum"),
        sum_x2=("_x2", "sum"),
    )
    numerator = grouped["sum_xy"] - grouped["sum_x"] * grouped["sum_y"] / grouped["count"]
    denominator = grouped["sum_x2"] - grouped["sum_x"] ** 2 / grouped["count"]
    slope = numerator / denominator.replace(0, np.nan)
    slope.loc[grouped["count"].lt(2)] = np.nan
    return slope.rename(f"{column}_monthly_slope")


def _margin_tenure_features(baseline: pd.DataFrame) -> pd.DataFrame:
    _require(
        baseline,
        {"id", "margin_net_pow_ele", "customer_tenure_days"},
        "baseline_features",
    )
    denominator = baseline["customer_tenure_days"] / 365 + 1
    output = baseline[["id"]].copy()
    output["margin_per_tenure_year"] = baseline["margin_net_pow_ele"] / denominator.replace(
        0, np.nan
    )
    return output


def _price_trend_features(price: pd.DataFrame) -> pd.DataFrame:
    _require(price, {"id", "price_date", *VARIABLE_PRICE_COLUMNS}, "price_data")
    prices = price.copy()
    prices["price_date"] = pd.to_datetime(prices["price_date"], errors="raise")
    prices = prices.loc[prices["price_date"].dt.year.eq(2015)].assign(
        price_month=lambda frame: frame["price_date"].dt.month
    )
    pieces = []
    for column in VARIABLE_PRICE_COLUMNS:
        annual = prices.groupby("id")[column].mean()
        recent = prices.loc[prices["price_month"].ge(10)].groupby("id")[column].mean()
        pre_august = prices.loc[prices["price_month"].le(7)].groupby("id")[column].mean()
        post_august = prices.loc[prices["price_month"].ge(8)].groupby("id")[column].mean()
        pieces.extend(
            [
                _monthly_slope(prices, column),
                (post_august - pre_august).rename(
                    f"{column}_post_aug_mean_minus_pre_aug_mean"
                ),
                (recent - annual).rename(f"{column}_mean_3m_minus_mean_12m"),
            ]
        )
    return pd.concat(pieces, axis=1).reset_index()


def _tariff_structure_features(price: pd.DataFrame) -> pd.DataFrame:
    _require(price, {"id", "price_date", *VARIABLE_PRICE_COLUMNS}, "price_data")
    prices = price.copy()
    prices["price_date"] = pd.to_datetime(prices["price_date"], errors="raise")
    prices = prices.loc[prices["price_date"].dt.year.eq(2015)].assign(
        price_month=lambda frame: frame["price_date"].dt.month
    )
    active = prices.groupby("id")[VARIABLE_PRICE_COLUMNS].agg(
        lambda values: bool(values.fillna(0).ne(0).any())
    )
    has_peak = active["price_peak_var"]
    has_mid = active["price_mid_peak_var"]
    structure = np.select(
        [
            ~has_peak & ~has_mid,
            has_peak & ~has_mid,
            has_peak & has_mid,
            ~has_peak & has_mid,
        ],
        ["off_peak_only", "off_peak_plus_peak", "three_period", "mid_without_peak"],
        default="unknown",
    )
    month_count = prices.groupby("id")["price_month"].nunique()
    output = pd.DataFrame(
        {
            "tariff_structure": structure,
            "active_variable_tariff_periods": active.astype(int).sum(axis=1),
            "price_month_count": month_count,
            "has_complete_price_year": month_count.eq(12),
        },
        index=active.index,
    )
    return output.reset_index()


def _event_timing_features(client: pd.DataFrame) -> pd.DataFrame:
    required = {"id", "date_modif_prod", "date_renewal", "date_end"}
    _require(client, required, "client_data")
    clients = client[sorted(required)].copy()
    for column in ["date_modif_prod", "date_renewal", "date_end"]:
        clients[column] = pd.to_datetime(clients[column], errors="raise")
    output = clients[["id"]].copy()
    output["days_product_modification_after_renewal"] = (
        clients["date_modif_prod"] - clients["date_renewal"]
    ).dt.days
    output["days_renewal_to_contract_end"] = (
        clients["date_end"] - clients["date_renewal"]
    ).dt.days
    return output


def build_candidate_feature_groups(
    client: pd.DataFrame,
    price: pd.DataFrame,
    baseline_features: pd.DataFrame,
    requested_groups: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Return one deterministic, customer-keyed frame per candidate group."""
    if baseline_features["id"].duplicated().any():
        raise ValueError("baseline_features must contain unique customer IDs")
    requested = requested_groups or list(CANDIDATE_FEATURE_GROUPS)
    unknown = sorted(set(requested).difference(CANDIDATE_FEATURE_GROUPS))
    if unknown:
        raise ValueError(f"Unknown candidate feature groups: {unknown}")
    customer_ids = baseline_features[["id"]]
    builders = {
        "margin_tenure": lambda: _margin_tenure_features(baseline_features),
        "price_trends": lambda: _price_trend_features(price),
        "tariff_structure": lambda: _tariff_structure_features(price),
        "event_timing": lambda: _event_timing_features(client),
    }
    output: dict[str, pd.DataFrame] = {}
    for name in requested:
        frame = builders[name]()
        joined = customer_ids.merge(frame, on="id", how="left", validate="one_to_one")
        if name == "tariff_structure":
            joined["tariff_structure"] = joined["tariff_structure"].fillna("unknown")
            joined["active_variable_tariff_periods"] = (
                joined["active_variable_tariff_periods"].fillna(0).astype(int)
            )
            joined["price_month_count"] = joined["price_month_count"].fillna(0).astype(int)
            joined["has_complete_price_year"] = joined["has_complete_price_year"].eq(True)
        expected = ["id", *CANDIDATE_FEATURE_GROUPS[name]]
        joined = joined[expected]
        if len(joined) != len(customer_ids) or joined["id"].duplicated().any():
            raise AssertionError(f"{name} changed customer cardinality")
        numeric = joined.select_dtypes(include="number")
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError(f"{name} generated infinite values")
        output[name] = joined
    return output


def combine_candidate_groups(
    baseline_features: pd.DataFrame,
    groups: Mapping[str, pd.DataFrame],
    selected_groups: list[str],
) -> pd.DataFrame:
    output = baseline_features.copy()
    for name in selected_groups:
        if name not in groups:
            raise ValueError(f"Unknown candidate feature group: {name}")
        output = output.merge(groups[name], on="id", how="left", validate="one_to_one")
    return output
