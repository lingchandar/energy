"""
QuantAlpha AI — Dataset Export Utility
========================================
Exports your entire PostgreSQL historical price database into a highly
compressed Apache Parquet file ('nifty500_prices.parquet') which you can
easily upload to Google Colab for free GPU training.

Run this script:
    python export_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

import os
from sqlalchemy import create_engine
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def main():
    print("==================================================")
    print("       QuantAlpha AI — Data Exporter")
    print("==================================================")

    if not DATABASE_URL:
        print("[ERROR] ERROR: DATABASE_URL not set in your .env file!")
        sys.exit(1)

    try:
        engine = create_engine(DATABASE_URL)
        
        # Query
        print("[DOWNLOAD] Querying all price records from PostgreSQL...")
        query = """
            SELECT c.symbol, p.trade_date, p.open, p.high, p.low, p.close, p.adj_close, p.volume
            FROM stock_prices_daily p
            JOIN companies c ON c.id = p.company_id
            ORDER BY c.symbol, p.trade_date ASC
        """
        df = pd.read_sql(query, engine)
        
        if df.empty:
            print("[ERROR] No price data found in the database. Run pull_real_data.py first!")
            sys.exit(1)
            
        print(f"[SUCCESS] Successfully retrieved {len(df)} records.")
        
        # Export to Parquet
        output_file = "nifty500_prices.parquet"
        print(f"[SAVE] Saving to '{output_file}'...")
        df.to_parquet(output_file, index=False, compression="snappy")
        
        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print(f"[DONE] EXPORT COMPLETE!")
        print(f"   File path: {Path(output_file).resolve()}")
        print(f"   File size: {file_size_mb:.2f} MB")
        print("\n[NEXT] Next Step: Upload this file to your Google Colab workspace.")
        
    except Exception as e:
        print(f"[ERROR] Failed to export data: {e}")
        sys.exit(1)

    print("==================================================")


if __name__ == "__main__":
    main()
