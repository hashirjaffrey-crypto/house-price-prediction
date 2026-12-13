"""Generate synthetic housing data.

Synthetic data only — no real listings. Prices are built from a known
formula (size, rooms, location premium, age, garage, renovation) plus
noise, so the relationships are recoverable but the numbers are invented.

Run:  python generate_data.py
Writes: data/houses.csv  (3,000 rows)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 3_000
OUT = Path(__file__).resolve().parent / "data" / "houses.csv"

LOCATION_PREMIUM = {"Urban": 80_000, "Suburban": 40_000, "Rural": 0}


def main():
    size_sqft = np.clip(RNG.normal(1800, 600, size=N), 600, 5000).round(0)
    bedrooms = np.clip((size_sqft / 450 + RNG.normal(0, 0.7, size=N)).round(0),
                       1, 6).astype(int)
    bathrooms = np.clip((bedrooms / 2 + RNG.normal(0, 0.5, size=N)).round(0),
                        1, 4).astype(int)
    age_years = RNG.integers(0, 81, size=N)
    location = RNG.choice(["Urban", "Suburban", "Rural"], size=N,
                          p=[0.35, 0.45, 0.20])
    lot_size_sqft = np.clip(RNG.normal(8000, 3000, size=N), 2000, 20000).round(0)
    garage = RNG.choice([0, 1, 2], size=N, p=[0.25, 0.50, 0.25])
    renovated = RNG.binomial(1, 0.30, size=N)
    has_pool = RNG.binomial(1, 0.08, size=N)

    premium = np.array([LOCATION_PREMIUM[loc] for loc in location])
    price = (
        40_000
        + 110 * size_sqft
        + 12_000 * bedrooms
        + 9_000 * bathrooms
        - 700 * age_years
        + premium
        + 3 * lot_size_sqft
        + 15_000 * garage
        + 20_000 * renovated
        + 25_000 * has_pool
        + RNG.normal(0, 20_000, size=N)
    )
    price = np.clip(price, 50_000, None).round(0)

    df = pd.DataFrame({
        "house_id": [f"HOUSE-{i:05d}" for i in range(1, N + 1)],
        "size_sqft": size_sqft.astype(int),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "location": location,
        "lot_size_sqft": lot_size_sqft.astype(int),
        "garage_spaces": garage,
        "renovated": renovated,
        "has_pool": has_pool,
        "price": price.astype(int),
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(df):,} rows)")
    print(f"Price: mean ${df['price'].mean():,.0f}, "
          f"median ${df['price'].median():,.0f}, "
          f"min ${df['price'].min():,.0f}, max ${df['price'].max():,.0f}")
    print(f"Mean price by location:\n{df.groupby('location')['price'].mean().round(0)}")


if __name__ == "__main__":
    main()
