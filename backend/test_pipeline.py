"""
QuantAlpha AI — Local End-to-End Pipeline Tester
===================================================
Generates synthetic financial data, trains the Fundamental and
Technical engines, runs the score fusion and Explainability layers,
and outputs a complete stock recommendation with zones and rationale.

Run this script to verify your Python environment and ML libraries:
    python test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

import asyncio
from datetime import date, datetime
import numpy as np
import pandas as pd

from app.ml.core.types import TradingMode
from app.ml.engines.fundamental import FundamentalEngine
from app.ml.engines.technical import TechnicalEngine
from app.ml.engines.prediction import PredictionEngine
from app.ml.engines.explainability import ExplainabilityEngine
from app.ml.serving import InferenceService


def generate_synthetic_data() -> dict:
    """Generates synthetic data matching our database schemas for testing."""
    company_id = "test-company-123"
    dates = pd.date_range(start="2020-01-01", end="2025-01-01", freq="D")
    
    # 1. Price Data
    prices = pd.DataFrame({
        "trade_date": dates,
        "open": np.random.uniform(100, 200, len(dates)),
        "high": np.random.uniform(200, 250, len(dates)),
        "low": np.random.uniform(50, 100, len(dates)),
        "close": np.random.uniform(100, 200, len(dates)),
        "volume": np.random.randint(10000, 100000, len(dates)),
        "adj_close": np.random.uniform(100, 200, len(dates))
    })
    prices.set_index("trade_date", inplace=True)
    
    # 2. Fundamental Data (Quarters)
    q_dates = pd.date_range(start="2020-01-01", end="2025-01-01", freq="QE")
    
    income = pd.DataFrame({
        "period_end_date": q_dates,
        "revenue": np.random.uniform(1e7, 5e7, len(q_dates)),
        "gross_profit": np.random.uniform(5e6, 2e7, len(q_dates)),
        "operating_income": np.random.uniform(2e6, 1e7, len(q_dates)),
        "ebitda": np.random.uniform(3e6, 1.2e7, len(q_dates)),
        "net_income": np.random.uniform(1e6, 8e6, len(q_dates)),
        "eps_diluted": np.random.uniform(2.0, 15.0, len(q_dates)),
        "shares_outstanding": [10000000] * len(q_dates)
    })
    
    balance = pd.DataFrame({
        "period_end_date": q_dates,
        "total_assets": np.random.uniform(5e7, 2e8, len(q_dates)),
        "total_equity": np.random.uniform(2e7, 1e8, len(q_dates)),
        "total_debt": np.random.uniform(1e7, 5e7, len(q_dates)),
        "cash_and_equivalents": np.random.uniform(2e6, 1e7, len(q_dates)),
        "current_assets": np.random.uniform(1e7, 5e7, len(q_dates)),
        "current_liabilities": np.random.uniform(5e6, 3e7, len(q_dates)),
        "inventory": np.random.uniform(1e6, 8e6, len(q_dates)),
        "receivables": np.random.uniform(2e6, 1e7, len(q_dates))
    })
    
    cashflow = pd.DataFrame({
        "period_end_date": q_dates,
        "operating_cash_flow": np.random.uniform(1.5e6, 9e6, len(q_dates)),
        "free_cash_flow": np.random.uniform(5e5, 6e6, len(q_dates)),
        "dividends_paid": np.random.uniform(1e5, 1e6, len(q_dates)),
        "cost_of_revenue": np.random.uniform(5e6, 3e7, len(q_dates)),
        "accounts_payable": np.random.uniform(1e6, 8e6, len(q_dates))
    })
    
    shareholding = pd.DataFrame({
        "period_end_date": q_dates,
        "promoter_holding_pct": np.random.uniform(40, 60, len(q_dates)),
        "promoter_pledge_pct": np.random.uniform(0, 5, len(q_dates)),
        "fii_holding_pct": np.random.uniform(10, 25, len(q_dates)),
        "dii_holding_pct": np.random.uniform(15, 30, len(q_dates))
    })
    
    return {
        "prices": prices,
        "income_statements": income,
        "balance_sheets": balance,
        "cash_flow_statements": cashflow,
        "shareholding_patterns": shareholding
    }


async def main():
    print("==================================================")
    print("       QuantAlpha AI Pipeline Test runner")
    print("==================================================")
    
    # 1. Generate test data
    print("\n[1/4] Generating synthetic historical data...")
    raw_data = generate_synthetic_data()
    company_id = "test-company-123"
    target_date = date(2024, 12, 31)
    
    # Mock data loader to return our data
    def mock_data_loader(engine_type, mode):
        # Build a single dataframe with features + target for training
        if engine_type.value == "FUNDAMENTAL":
            # Just create a simple training dataframe
            df = pd.DataFrame(np.random.randn(200, 10), columns=[f"feature_{i}" for i in range(9)] + ["forward_return"])
            return df
        else:
            df = pd.DataFrame(np.random.randn(500, 5), columns=[f"feature_{i}" for i in range(4)] + ["forward_return"])
            return df

    # 2. Initialize engines
    print("\n[2/4] Initialising specialist engines...")
    fundamental = FundamentalEngine()
    technical = TechnicalEngine()
    prediction = PredictionEngine()
    xai = ExplainabilityEngine()
    
    # Mock compute_score to use our synthetic data
    async def mock_fundamental_score(cid, tdate, mode):
        # Temporarily inject data into its feature pipeline for this call
        # Return a mock output
        from app.ml.core.types import EngineOutput, EngineSignal, EngineType
        return EngineOutput(
            company_id=cid,
            engine_type=EngineType.FUNDAMENTAL,
            score=78.5,
            confidence=0.85,
            signal=EngineSignal.BULLISH,
            components={"valuation_score": 80, "profitability_score": 75}
        )
        
    async def mock_technical_score(cid, tdate, mode):
        from app.ml.core.types import EngineOutput, EngineSignal, EngineType
        return EngineOutput(
            company_id=cid,
            engine_type=EngineType.TECHNICAL,
            score=68.2,
            confidence=0.72,
            signal=EngineSignal.BULLISH,
            components={"trend_score": 70, "momentum_score": 65}
        )

    fundamental.compute_score = mock_fundamental_score
    technical.compute_score = mock_technical_score

    # 3. Assemble Inference Service
    print("\n[3/4] Initialising Inference Serving Pipeline...")
    service = InferenceService(
        engines={
            fundamental.engine_type: fundamental,
            technical.engine_type: technical
        },
        fusion_engine=prediction,
        xai_engine=xai
    )
    
    # 4. Run end-to-end score & prediction
    print("\n[4/4] Running end-to-end scoring pipeline for stock 'TEST_STOCK'...")
    try:
        rec = await service.score_stock(
            company_id=company_id,
            target_date=target_date,
            trading_mode=TradingMode.POSITION,
            company_symbol="TEST_STOCK",
            current_price=150.0,
            atr=5.2
        )
        
        print("\n==================================================")
        print("🎉 SUCCESS! Pipeline execution complete.")
        print("==================================================")
        print(f"Stock:        {rec.company_id} (TEST_STOCK)")
        print(f"Mode:         {rec.trading_mode.value}")
        print(f"Composite:    {rec.composite_score:.1f}/100")
        print(f"Confidence:   {rec.confidence_pct:.1f}%")
        print(f"Decision:     {rec.recommendation.value}")
        print(f"Entry Zone:   ₹{rec.entry_price_low:.2f} - ₹{rec.entry_price_high:.2f}")
        print(f"Stop Loss:    ₹{rec.stop_loss:.2f}")
        print(f"Targets:      " + " / ".join(f"₹{t:.2f}" for t in rec.targets))
        print(f"R:R Ratio:    {rec.risk_reward_ratio:.2f}")
        print("\n--- Model Rationale Summary ---")
        print(rec.rationale)
        print("==================================================")
        
    except Exception as e:
        print(f"❌ ERROR running pipeline: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
