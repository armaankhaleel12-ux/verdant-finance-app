"""
process_esg.py
--------------
Reads the raw Refinitiv ESG dataset ("ESG Data 2026 Full.csv"), which is in
long format (one row per metric per company-year), pivots it into a flat
table with one row per company-year, keeps only the columns needed by
the Sustainable Portfolio Recommender, and saves the result to
clean_esg_app_data.csv.

Usage:
    python process_esg.py
"""

import pandas as pd
import sys


def main():
    # ------------------------------------------------------------------
    # 1. Read the raw CSV
    # ------------------------------------------------------------------
    input_path = "ESG Data 2026 Full.csv"
    print(f"Reading {input_path} ...")
    raw = pd.read_csv(input_path, low_memory=False)
    print(f"  Raw shape: {raw.shape}")
    print(f"  Raw columns: {list(raw.columns)}")

    # ------------------------------------------------------------------
    # 2. Define the fields we want and how to extract them
    # ------------------------------------------------------------------
    # Score-type fields: numeric value lives in `valuescore`
    score_fields = [
        "ESGCombinedScore",
        "EnvironmentPillarScore",
        "SocialPillarScore",
        "GovernancePillarScore",
        "ESGCControversiesScore",
        "ESGEmissionsScore",
        "ESGWorkforceScore",
        "ESGHumanRightsScore",
        "ESGCommunityScore",
        "ESGManagementScore",
        "ESGShareholdersScore",
    ]

    # Flag-type fields: boolean value lives in `value` as "true"/"false"
    flag_fields = [
        "TobaccoProducerFlag",
        "AlcoholProducerFlag",
        "GamblingOperatorOrProducerFlag",
        "MilitaryWeaponsOrPersonnelFlag",
        "NuclearWeaponsFlag",
        "ThermalCoalProducerFlag",
        "OilAndGasProducerFlag",
        "OilAndGasProcessingTransportationDistributionFlag",
    ]

    all_fields = score_fields + flag_fields

    # ------------------------------------------------------------------
    # 3. Filter to only the rows we need and pivot
    # ------------------------------------------------------------------
    subset = raw[raw["fieldname"].isin(all_fields)].copy()

    # For score fields, the numeric score is in `valuescore`.
    # For flag fields, the boolean is in `value` ("true"/"false").
    # We unify into a single `metric_value` column before pivoting.
    def extract_value(row):
        """Return the relevant value depending on whether the field is a
        score (numeric in valuescore) or a flag (string in value)."""
        if row["fieldname"] in flag_fields:
            return 1.0 if str(row["value"]).strip().lower() == "true" else 0.0
        return row["valuescore"]

    subset["metric_value"] = subset.apply(extract_value, axis=1)

    # Pivot: one row per (ticker, comname, year), one column per fieldname
    pivot_keys = ["ticker", "comname", "year"]
    pivoted = subset.pivot_table(
        index=pivot_keys,
        columns="fieldname",
        values="metric_value",
        aggfunc="first",  # take first value if duplicates exist
    ).reset_index()

    # Flatten column names (pivot_table creates a MultiIndex)
    pivoted.columns.name = None

    print(f"\n  Pivoted shape: {pivoted.shape}")
    print(f"  Pivoted columns: {list(pivoted.columns)}")

    # ------------------------------------------------------------------
    # 4. Keep only the desired columns (skip any that don't exist)
    # ------------------------------------------------------------------
    desired_columns = pivot_keys + all_fields
    keep = [c for c in desired_columns if c in pivoted.columns]
    skipped = [c for c in desired_columns if c not in pivoted.columns]
    if skipped:
        print(f"\n  Skipped (not present): {skipped}")

    df = pivoted[keep].copy()

    # ------------------------------------------------------------------
    # 5. Remove rows where ticker is null
    # ------------------------------------------------------------------
    before = len(df)
    df = df[df["ticker"].notna()].copy()
    print(f"\n  Dropped {before - len(df)} rows with null ticker")

    # ------------------------------------------------------------------
    # 6. Clean ticker: uppercase, strip whitespace
    # ------------------------------------------------------------------
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()

    # ------------------------------------------------------------------
    # 7. Coerce numeric columns to numeric (errors='coerce')
    # ------------------------------------------------------------------
    numeric_cols = [c for c in df.columns if c not in ["ticker", "comname"]]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Scale score columns from 0-1 to 0-100 for readability
    for col in score_fields:
        if col in df.columns:
            df[col] = df[col] * 100

    # ------------------------------------------------------------------
    # 8. Save to clean_esg_app_data.csv
    # ------------------------------------------------------------------
    output_path = "clean_esg_app_data.csv"
    df.to_csv(output_path, index=False)
    print(f"\n  Saved to {output_path}")
    print(f"  Row count:          {len(df)}")
    print(f"  Unique ticker count: {df['ticker'].nunique()}")
    print(f"  Year range:          {int(df['year'].min())} - {int(df['year'].max())}")
    print("\nDone.")


if __name__ == "__main__":
    main()
