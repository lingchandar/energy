"""
QuantAlpha AI — Database Verification Summary
===============================================
Queries your local PostgreSQL database to inspect the ingested data:
- Number of companies registered.
- Total price rows loaded.
- Date ranges (oldest to newest price date).
- Row count per symbol.

Run this script to verify your database holds the correct data:
    python check_db_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

def main():
    print("==================================================")
    print("      QuantAlpha AI — Database Data Inspector")
    print("==================================================")

    if not DATABASE_URL:
        print("ERROR: DATABASE_URL is not set in your .env file!")
        sys.exit(1)

    try:
        engine = create_engine(DATABASE_URL)
        
        # 1. Total Companies
        with engine.connect() as conn:
            company_count = conn.execute(text("SELECT COUNT(*) FROM companies")).scalar()
            price_count = conn.execute(text("SELECT COUNT(*) FROM stock_prices_daily")).scalar()
            
            print(f"\n[1/3] Database Stats:")
            print(f"  Total Companies Registered: {company_count}")
            print(f"  Total Daily Price Rows:    {price_count}")
            
            if price_count == 0:
                print("  Warning: No price data found in stock_prices_daily table.")
                return

            # 2. Date Range
            date_range = conn.execute(text(
                "SELECT MIN(trade_date), MAX(trade_date) FROM stock_prices_daily"
            )).fetchone()
            print(f"\n[2/3] Price Date Coverage:")
            print(f"  Oldest Price Date:        {date_range[0]}")
            print(f"  Newest Price Date:        {date_range[1]}")

            # 3. Breakdown per Symbol
            print(f"\n[3/3] Price Row Count per Symbol (Top 10):")
            breakdown = conn.execute(text("""
                SELECT c.symbol, COUNT(p.id) as row_count 
                FROM companies c 
                JOIN stock_prices_daily p ON c.id = p.company_id 
                GROUP BY c.symbol 
                ORDER BY row_count DESC 
                LIMIT 10
            """)).fetchall()
            
            for symbol, count in breakdown:
                print(f"  {symbol.ljust(12)}: {count} rows")
                
    except Exception as e:
        print(f"ERROR connecting to or reading from database: {e}")
        sys.exit(1)
        
    print("\n==================================================")

if __name__ == "__main__":
    main()
