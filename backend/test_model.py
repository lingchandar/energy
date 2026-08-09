import os
import pandas as pd
import torch
import asyncio
from datetime import date
from app.ml.engines.technical.engine import TechnicalEngine
from app.ml.core.types import TradingMode

async def main():
    print("==================================================")
    print("      QuantAlpha AI — Model Evaluation Test")
    print("==================================================")
    print("\n[INIT] Initializing Technical Engine...")
    engine = TechnicalEngine()

    print("[LOAD] Loading Trained Checkpoints from disk...")
    transformer_path = os.path.join(".checkpoints", "transformer_position.pt")
    lstm_path = os.path.join(".checkpoints", "lstm_position.pt")
    
    if not os.path.exists(transformer_path) or not os.path.exists(lstm_path):
        print("ERROR: Checkpoint files not found in .checkpoints folder!")
        return

    # Load weights
    engine.load_weights(transformer_path, lstm_path, lookback=60)
    print("[SUCCESS] Checkpoints loaded and PyTorch models initialized.")

    print("\n[DATA] Loading Parquet dataset to calibrate scalers...")
    raw_prices = pd.read_parquet("nifty500_prices.parquet")
    print(f"       Loaded {len(raw_prices)} raw price rows.")

    print("[PROCESS] Computing Technical Indicators for Calibration...")
    # Just grab a sample of data (e.g. RELIANCE and INFY) to calibrate quickly
    sample_df = raw_prices[raw_prices['symbol'].isin(["RELIANCE", "INFY"])].copy()
    
    features_list = []
    for symbol, group in sample_df.groupby("symbol"):
        group_df = group.set_index("trade_date").copy()
        indicators = engine.feature_set.compute({"prices": group_df}, company_id=str(symbol), target_date=date.today())
        indicators.reset_index(inplace=True)
        features_list.append(indicators)
        
    calibration_df = pd.concat(features_list, ignore_index=True)
    engine.calibrate_scaler(calibration_df)
    print("[SUCCESS] Feature scaler calibrated with mean and standard deviation.")

    print("\n[TEST] Running Inference on Sample Data...")
    
    # Test on a specific target date
    target = date(2023, 12, 1)
    
    # For compute_score to work outside the full pipeline, we need to inject the features manually 
    # OR we let the FeaturePipeline compute them. 
    # But FeaturePipeline relies on DataLoader which requires DB.
    # Actually, we can inject raw data directly into the pipeline!
    
    for symbol in ["RELIANCE", "INFY"]:
        print(f"\n--- Inference: {symbol} ---")
        
        group_df = raw_prices[raw_prices['symbol'] == symbol].set_index('trade_date')
        
        # Manually compute features for this symbol up to the target date
        features = engine.feature_set.compute({"prices": group_df}, company_id=symbol, target_date=target)
        
        # Monkeypatch the pipeline compute just for this test so we don't need DB
        engine.pipeline.compute = lambda feature_set, raw_data, company_id, target_date: features
        
        score_output = await engine.compute_score(
            company_id=symbol,
            target_date=target,
            trading_mode=TradingMode.POSITION
        )
        
        print(f"Final AI Score (0-100): {score_output.score:.2f}")
        print(f"AI Confidence:          {score_output.confidence * 100:.1f}%")
        
        if "prediction" in score_output.metadata:
            pred = score_output.metadata["prediction"]
            print(f"Predicted Return:       {pred['expected_return_pct']:.2f}%")
            print(f"Probability of UP:      {pred['upward_probability'] * 100:.1f}%")
            print(f"Expected Holding Days:  {pred['expected_holding_days']}")
        else:
            print("Using Heuristic Fallback (Not enough data/Failed).")

if __name__ == "__main__":
    asyncio.run(main())
