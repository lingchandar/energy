"""
QuantAlpha AI — Technical Engine Training Pipeline
===================================================
1. Fetches real daily price records from PostgreSQL.
2. Computes 30+ technical indicators (RSI, MACD, etc.) using TechnicalFeatureSet.
3. Computes training targets: forward 90-day returns and direction.
4. Performs walk-forward split (2015-2023 for training, 2024-2026 for validation).
5. Trains PyTorch Transformer and BiLSTM models on your Intel CPU.
6. Saves the trained models.

Usage:
    python train_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

import os
import time
from datetime import date
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

from app.ml.core.types import TradingMode
from app.ml.engines.technical import TechnicalEngine

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def load_prices_from_db(engine) -> pd.DataFrame:
    """Loads all daily price rows from the database."""
    print("[DOWNLOAD] Loading historical price data from PostgreSQL...")
    query = """
        SELECT c.symbol, p.trade_date, p.open, p.high, p.low, p.close, p.adj_close, p.volume
        FROM stock_prices_daily p
        JOIN companies c ON c.id = p.company_id
        ORDER BY c.symbol, p.trade_date ASC
    """
    df = pd.read_sql(query, engine)
    print(f"[SUCCESS] Loaded {len(df)} price rows.")
    return df


def prepare_dataset(df: pd.DataFrame, engine_instance: TechnicalEngine, target_horizon: int = 90) -> pd.DataFrame:
    """
    Computes technical indicators and target labels for each stock.
    
    Targets:
    - forward_return: % price change over next 90 days.
    - is_positive: 1 if forward_return > 0 else 0.
    - holding_days: static target horizon (90).
    """
    print("[PROCESS] Calculating features & target labels for each stock...")
    processed_dfs = []
    
    # Process each symbol separately to avoid overlapping indicators
    for symbol, group in df.groupby("symbol"):
        group = group.copy()
        
        # Calculate Technical Indicators
        # In a real run, FeatureSet expects a dict with key 'prices'
        # We index it by trade_date
        prices_df = group.set_index("trade_date")
        
        # Compute indicators using our TechnicalFeatureSet
        indicators_df = engine_instance.feature_set.compute(
            {"prices": prices_df},
            company_id=str(symbol),
            target_date=date.today()
        )
        
        # Compute targets
        # forward_return = % change from current close to close 90 days in the future
        # (Shift is negative to look forward into the future)
        indicators_df["forward_return"] = (prices_df["close"].shift(-target_horizon) / prices_df["close"] - 1.0) * 100.0
        indicators_df["is_positive"] = (indicators_df["forward_return"] > 0).astype(int)
        indicators_df["holding_days"] = float(target_horizon)
        
        # Drop rows where target is NaN (the last 90 days of the dataset)
        indicators_df.dropna(subset=["forward_return"], inplace=True)
        
        # Preserve trade_date as a column for splitting
        indicators_df.reset_index(inplace=True)
        
        processed_dfs.append(indicators_df)
        
    return pd.concat(processed_dfs, ignore_index=True)


def main():
    if not DATABASE_URL:
        print("[ERROR] DATABASE_URL not set in your .env file!")
        sys.exit(1)
        
    db_engine = create_engine(DATABASE_URL)
    
    # Load prices
    raw_prices = load_prices_from_db(db_engine)
    if raw_prices.empty:
        print("[ERROR] No price data found in the database. Run pull_real_data.py first!")
        sys.exit(1)
        
    # Initialize Technical Engine
    engine = TechnicalEngine()
    
    # Process features and targets (Position mode = 90 day horizon)
    dataset = prepare_dataset(raw_prices, engine, target_horizon=90)
    
    # Split by date (Walk-Forward Split)
    # Train: 2015-01-01 to 2023-12-31
    # Val: 2024-01-01 to 2026-12-31
    print("\n[SPLIT] Splitting data into training and validation sets...")
    
    dataset["trade_date"] = pd.to_datetime(dataset["trade_date"])
    
    train_df = dataset[dataset["trade_date"] < "2024-01-01"].copy()
    val_df = dataset[dataset["trade_date"] >= "2024-01-01"].copy()
    
    print(f"[STATS] Training records:   {len(train_df)} rows")
    print(f"[STATS] Validation records: {len(val_df)} rows")
    
    if len(train_df) < 100 or len(val_df) < 50:
        print("[ERROR] Not enough data rows to train the PyTorch models. Try pulling a larger date range!")
        sys.exit(1)
        
    # Run the training loop!
    print("\n[START] Starting PyTorch Model Training (Transformer & LSTM)...")
    print("   (This runs on your CPU. This may take 1-3 minutes depending on your CPU speed)\n")
    
    try:
        result = engine.train(
            training_data=train_df,
            validation_data=val_df,
            trading_mode=TradingMode.POSITION
        )
        
        print("\n==================================================")
        print("[DONE] TRAINING COMPLETED SUCCESSFULLY!")
        print("==================================================")
        print(f"Engine Type:        {result.engine_type.value}")
        print(f"Model Version:      {result.model_version}")
        print(f"Training Duration:  {result.training_duration_seconds:.1f} seconds")
        print(f"Training Samples:   {result.training_samples}")
        print(f"Validation Samples: {result.validation_samples}")
        print("\n[METRIC] Validation Metrics:")
        for metric_name, value in result.metrics.items():
            print(f"[TREND] {metric_name.ljust(25)}: {value:.6f}")
        print("==================================================")
        
        # Save model state locally
        # Since MLflow server is not running locally, we save to local checkpoints
        os.makedirs(".checkpoints", exist_ok=True)
        import torch
        torch.save(engine._transformer.state_dict(), ".checkpoints/transformer_position.pt")
        torch.save(engine._lstm.state_dict(), ".checkpoints/lstm_position.pt")
        print("[SAVE] Saved PyTorch model checkpoints to '.checkpoints/' folder.")
        
    except Exception as e:
        print(f"[ERROR] ERROR during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
