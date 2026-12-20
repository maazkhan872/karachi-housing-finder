"""
Take-Home Exercise Starter: Pure Pandas + NumPy + SQLite service
================================================================
Fill in each `# TODO` below using the hints, then verify with:
  pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
"""

import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

# Added by Maaz: final column list, so the saved table always has the same columns in the same order
CLEAN_COLUMNS = [
    "listing_id",
    "title",
    "area_id",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]


# Added by Maaz: H101 appears twice, so keep only the first row of each listing_id
def _remove_duplicate_listings(listings_df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row of every listing_id (the portal re-posted H101)."""
    return listings_df.drop_duplicates(subset=["listing_id"], keep="first")

# Added by Maaz: area_raw is messy (" dha phase 6 ", "DHA-6"), so clean it with AREA_MAP and attach area_id
def _attach_areas(listings_df: pd.DataFrame, areas_df: pd.DataFrame) -> pd.DataFrame:
    """Standardise area_raw into area_name and attach the matching area_id.

    Raises ValueError if a spelling is not in AREA_MAP or has no row in areas_df,
    so a new alias can never silently drop listings.
    """
    attached = listings_df.copy()
    attached["area_name"] = attached["area_raw"].astype(str).str.strip().str.lower().map(AREA_MAP)
    area_lookup = dict(zip(areas_df["area_name"], areas_df["area_id"]))
    attached["area_id"] = attached["area_name"].map(area_lookup)

    unmapped = attached.loc[attached["area_id"].isna(), "area_raw"].unique().tolist()
    if unmapped:
        raise ValueError(f"Unmapped neighborhood spellings, add them to AREA_MAP: {unmapped}")
    return attached


# Added by Maaz: drop prices <= 0 (-2.5), then outliers above Q3 + 1.5*IQR (999.0)
def _drop_bad_prices(listings_df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Drop impossible prices (<= 0), then outliers above Q3 + 1.5 * IQR.

    The IQR limit is computed after the impossible prices are removed so that a
    negative typo cannot pull Q1 down and distort the limit.
    Returns (filtered_df, negative_prices_dropped, outlier_prices_dropped).
    """
    positive = listings_df[listings_df["price_crore"] > 0]
    negative_dropped = len(listings_df) - len(positive)

    q1 = positive["price_crore"].quantile(0.25)
    q3 = positive["price_crore"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)

    inliers = positive[positive["price_crore"] <= upper_limit]
    outliers_dropped = len(positive) - len(inliers)
    return inliers, negative_dropped, outliers_dropped


# Added by Maaz: save the clean tables to SQLite (replace) and write quality_report.json next to the DB
def _save_outputs(areas_df: pd.DataFrame, clean_df: pd.DataFrame, report: dict, db_path: Path) -> None:
    """Replace the areas/listings tables and write quality_report.json next to the database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        areas_df.to_sql("areas", conn, if_exists="replace", index=False)
        clean_df.to_sql("listings", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()

    (db_path.parent / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
        # Edited by Maaz: replaced the starter TODO with the real cleaning steps
    report: dict = {"raw_listings": len(raw_listings_df)}

    deduped = _remove_duplicate_listings(raw_listings_df)
    report["duplicates_removed"] = len(raw_listings_df) - len(deduped)

    with_areas = _attach_areas(deduped, areas_df)

    priced, negative_dropped, outliers_dropped = _drop_bad_prices(with_areas)
    report["negative_prices_dropped"] = negative_dropped
    report["outlier_prices_dropped"] = outliers_dropped

    # year_built is optional: blank values stay as NULL instead of dropping the home.
    clean = priced[CLEAN_COLUMNS].copy()
    clean["year_built"] = clean["year_built"].astype("Int64")
    clean = clean.reset_index(drop=True)
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())
    report["clean_listings"] = len(clean)

    # Edited by Maaz: save to SQLite and JSON before returning
    _save_outputs(areas_df, clean, report, db_path)
    return clean, report

def query_all_listings(db_path: Path) -> pd.DataFrame:
        # Edited by Maaz: INNER JOIN listings + areas on area_id, ordered by listing_id
    sql = """
        SELECT l.listing_id, l.title, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
        # Edited by Maaz: INNER JOIN + GROUP BY area, keep areas with at least min_listings (parameterized HAVING)
    sql = """
        SELECT a.area_name, a.zone,
               COUNT(l.listing_id) AS listings_count,
               ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
               ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM areas AS a
        INNER JOIN listings AS l ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC
    """
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(sql, conn, params=(min_listings,))
    finally:
        conn.close()


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    # TODO (Task 2c): Find neighborhoods in LEFT table (`areas a`) with NO matching rows in `listings l`
    # Hint:
    #   FROM areas a LEFT JOIN listings l ON a.area_id = l.area_id WHERE l.listing_id IS NULL;
    #   Should return Bahria Town!
    raise NotImplementedError("Task 2c: Implement query_empty_areas() in housing_service.py")


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Rank the closest matching Karachi homes by [bedrooms, sqft, price_crore].
    Uses min-max scaling (0..1) + Euclidean distance (`np.linalg.norm(home_vec - target_vec)`).
    """
    # TODO (Task 3): Implement min-max scaling + Euclidean distance matching
    # Hints:
    #   1. Convert MATCH_FEATURE_COLS to a 2D float NumPy array:
    #        raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)
    #   2. Min-max scale columns to 0..1:
    #        col_min = raw_matrix.min(axis=0)
    #        col_max = raw_matrix.max(axis=0)
    #        safe_span = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
    #        norm_matrix = (raw_matrix - col_min) / safe_span
    #   3. Scale target vector with the EXACT same col_min and safe_span:
    #        target_raw = np.array([float(target_bedrooms), float(target_sqft), float(target_price_crore)])
    #        target_norm = (target_raw - col_min) / safe_span
    #   4. Compute distance per home: dist = float(np.linalg.norm(norm_matrix[i] - target_norm))
    #   5. Convert distance to 0..100% match score:
    #        max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    #        match_pct = round(max(0.0, 1.0 - dist / max_dist) * 100, 1)
    #   6. Attach `ranked["match_pct"] = match_scores`, sort descending, return `.head(top_n)`.
    raise NotImplementedError("Task 3: Implement find_similar_homes() in housing_service.py")
