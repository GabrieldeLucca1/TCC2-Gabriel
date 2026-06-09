"""Load CSV data into PostgreSQL."""
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.database.connection import SessionLocal, engine
from src.database.models import Base, CloudInstance

APP_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = APP_ROOT / "data" / "cloud_instances_training_data.csv"

REQUIRED_COLS = [
    "provider", "instance_type", "vcpus", "ram_gb", "region", "os",
    "price_per_hour_usd", "price_per_month_usd", "price_type",
    "gpu_count", "category", "instance_family",
]

def load_csv_to_db():
    print(f"Loading CSV from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)

    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Providers: {df['provider'].value_counts().to_dict()}")

    print("Clearing existing instances...")
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE TABLE cloud_instances CASCADE"))
        conn.commit()

    print("Inserting instances...")
    db = SessionLocal()
    inserted = 0

    for _, row in df.iterrows():
        try:
            inst = CloudInstance(
                provider=row["provider"],
                instance_type=str(row["instance_type"]),
                vcpus=int(row["vcpus"]),
                ram_gb=float(row["ram_gb"]),
                region=str(row["region"]),
                os=str(row["os"]),
                price_per_hour_usd=float(row["price_per_hour_usd"]),
                price_per_month_usd=float(row["price_per_month_usd"]),
                price_type=str(row.get("price_type", "on_demand")),
                gpu_count=int(row.get("gpu_count", 0)),
                gpu_model=str(row.get("gpu_model")) if pd.notna(row.get("gpu_model")) else None,
                category=str(row.get("category")) if pd.notna(row.get("category")) else None,
                instance_family=str(row.get("instance_family")) if pd.notna(row.get("instance_family")) else None,
                architecture=str(row.get("architecture")) if pd.notna(row.get("architecture")) else None,
                network_performance=str(row.get("network_performance")) if pd.notna(row.get("network_performance")) else None,
                burstable=bool(row.get("burstable", False)),
                enhanced_networking=bool(row.get("enhanced_networking", False)),
                ram_per_vcpu=float(row["ram_gb"]) / float(row["vcpus"]) if float(row["vcpus"]) > 0 else 0,
            )
            db.add(inst)
            inserted += 1

            if inserted % 5000 == 0:
                db.commit()
                print(f"  Inserted {inserted}...")

        except Exception as e:
            print(f"Error on row {inserted}: {e}")
            continue

    db.commit()
    db.close()

    print(f"\nDone! Total inserted: {inserted}")

    print("\nVerifying providers in DB:")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT provider, COUNT(*) FROM cloud_instances GROUP BY provider"))
        for row in result:
            print(f"  {row[0]}: {row[1]} instances")

if __name__ == "__main__":
    load_csv_to_db()
