"""
QuantAlpha AI — Real Market Data Ingestion Pipeline
=====================================================
Downloads official daily OHLCV historical price data (2015-2026) for
specified NSE stock symbols using 'yfinance', registers the companies
in the database, dynamically creates PostgreSQL partition tables, and
saves the prices into the database.

Usage:
    python pull_real_data.py --symbols RELIANCE,TCS,INFY,HDFCBANK --start 2020-01-01
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

import argparse
import os
from datetime import date, datetime, timedelta
import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

from app.models import Base, Company, StockPriceDaily
from app.models.enums import Exchange, MarketCapCategory

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def create_partition_if_not_exists(engine, target_date: date):
    """
    Dynamically creates monthly partitions in PostgreSQL for stock_prices_daily.
    Without this, PostgreSQL will crash if you insert a date without a partition.
    """
    year = target_date.year
    month = target_date.month
    partition_name = f"stock_prices_daily_{year}_{month:02d}"
    
    start_date = f"{year}-{month:02d}-01"
    if month == 12:
        end_date = f"{year+1}-01-01"
    else:
        end_date = f"{year}-{month+1:02d}-01"
        
    query = f"""
    CREATE TABLE IF NOT EXISTS {partition_name} PARTITION OF stock_prices_daily
    FOR VALUES FROM ('{start_date}') TO ('{end_date}');
    """
    with engine.connect() as conn:
        conn.execute(text(query))
        conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Pull real NSE market data")
    parser.add_argument("--symbols", type=str, default="RELIANCE,TCS,INFY,HDFCBANK", help="Comma-separated NSE tickers")
    parser.add_argument("--start", type=str, default="2015-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2026-12-31", help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    if not DATABASE_URL:
        print("[ERROR] ERROR: DATABASE_URL not set in your .env file!")
        sys.exit(1)

    import urllib.request
    import csv

    symbols = []
    if args.symbols.upper() == "NIFTY500":
        print("[DOWNLOAD] Fetching official Nifty 500 constituents list from NSE...")
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                lines = [line.decode('utf-8') for line in response.readlines()]
                reader = csv.DictReader(lines)
                symbols = [row['Symbol'].strip().upper() for row in reader if 'Symbol' in row]
            print(f"[SUCCESS] Found {len(symbols)} symbols in Nifty 500 index.")
        except Exception as e:
            print(f"[ERROR] Failed to fetch Nifty 500 list: {e}")
            sys.exit(1)
            
    elif args.symbols.upper() == "NIFTY50":
        print("[DOWNLOAD] Fetching official Nifty 50 constituents list from NSE...")
        url = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response:
                lines = [line.decode('utf-8') for line in response.readlines()]
                reader = csv.DictReader(lines)
                symbols = [row['Symbol'].strip().upper() for row in reader if 'Symbol' in row]
            print(f"[SUCCESS] Found {len(symbols)} symbols in Nifty 50 index.")
        except Exception as e:
            print(f"[ERROR] Failed to fetch Nifty 50 list: {e}")
            sys.exit(1)
            
    else:
        symbols = [s.strip().upper() for s in args.symbols.split(",")]

    engine = create_engine(DATABASE_URL)

    print("==================================================")
    print("   QuantAlpha AI — Real Market Data Downloader")
    print("==================================================")
    if len(symbols) > 10:
        print(f"Symbols:      {len(symbols)} symbols (Index constituent download)")
    else:
        print(f"Symbols:      {', '.join(symbols)}")
    print(f"Time Range:   {args.start} to {args.end}")
    print("==================================================\n")

    # Ensure tables are built
    Base.metadata.create_all(engine)

    for symbol in symbols:
        ticker = f"{symbol}.NS"  # .NS is the suffix for National Stock Exchange of India (NSE)
        print(f"[DOWNLOAD] Downloading data for {ticker} from yfinance...")
        
        try:
            # Download OHLCV data
            df = yf.download(ticker, start=args.start, end=args.end)
            if df.empty:
                print(f"[WARNING] Warning: No data returned for {ticker}")
                continue
                
            # Flatten multi-index columns if present (standard in new yfinance versions)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
                
            print(f"   Downloaded {len(df)} days of historical data.")

            # 1. Register or update Company in master table
            with engine.connect() as conn:
                # Check if company already exists
                res = conn.execute(
                    text("SELECT id FROM companies WHERE symbol = :symbol"),
                    {"symbol": symbol}
                ).fetchone()
                
                if res:
                    company_uuid = res[0]
                    print(f"   Company {symbol} already registered in database.")
                else:
                    # Insert new company
                    import uuid
                    company_uuid = uuid.uuid4()
                    conn.execute(
                        text("""
                            INSERT INTO companies (id, symbol, isin, name, exchange, is_active, created_at, updated_at) 
                            VALUES (:id, :symbol, :isin, :name, 'NSE', true, NOW(), NOW())
                        """),
                        {
                            "id": company_uuid,
                            "symbol": symbol,
                            "isin": f"INE{np.random.randint(100000000, 999999999)}", # Generate mock ISIN
                            "name": f"{symbol} India Limited"
                        }
                    )
                    conn.commit()
                    print(f"[SUCCESS] Registered new Company: {symbol} in database.")

            # 2. Insert price rows, checking and creating monthly partitions on the fly
            print(f"[PROCESS] Saving prices to database for {symbol}...")
            
            # Prepare rows
            price_inserted_count = 0
            
            with engine.begin() as conn:
                for timestamp, row in df.iterrows():
                    trade_date = timestamp.date()
                    
                    # Check / Create monthly partition for this date
                    create_partition_if_not_exists(engine, trade_date)
                    
                    # Extract values safely to handle different pandas and yfinance structures
                    def _get_val(col_name, default_fallback=None):
                        for name in [col_name, col_name.lower(), col_name.upper()]:
                            if name in row.index:
                                val = row[name]
                                if isinstance(val, pd.Series):
                                    return val.iloc[0]
                                return val
                        if default_fallback and default_fallback in row.index:
                            val = row[default_fallback]
                            if isinstance(val, pd.Series):
                                return val.iloc[0]
                            return val
                        return 0.0

                    close_val = float(_get_val('Close'))
                    open_val = float(_get_val('Open'))
                    high_val = float(_get_val('High'))
                    low_val = float(_get_val('Low'))
                    volume_val = int(_get_val('Volume'))
                    adj_close_val = float(_get_val('Adj Close', 'Close'))
                    
                    # Avoid duplicates
                    exists = conn.execute(
                        text("SELECT 1 FROM stock_prices_daily WHERE company_id = :cid AND trade_date = :dt"),
                        {"cid": company_uuid, "dt": trade_date}
                    ).fetchone()
                    
                    if not exists:
                        conn.execute(
                            text("""
                                INSERT INTO stock_prices_daily 
                                (company_id, trade_date, open, high, low, close, adj_close, volume)
                                VALUES (:cid, :dt, :open, :high, :low, :close, :adj_close, :volume)
                            """),
                            {
                                "cid": company_uuid,
                                "dt": trade_date,
                                "open": open_val,
                                "high": high_val,
                                "low": low_val,
                                "close": close_val,
                                "adj_close": adj_close_val,
                                "volume": volume_val
                            }
                        )
                        price_inserted_count += 1

            print(f"[DONE] Successfully saved {price_inserted_count} price rows for {symbol}.\n")

        except Exception as e:
            print(f"[ERROR] Failed to ingest data for {symbol}: {e}")
            import traceback
            traceback.print_exc()

    print("==================================================")
    print("   Data collection task completed successfully!")
    print("==================================================")


if __name__ == "__main__":
    import numpy as np
    main()
