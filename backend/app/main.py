from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import date
import os
import pandas as pd
import yfinance as yf

from app.ml.core.types import TradingMode, EngineType
from app.ml.engines.technical.engine import TechnicalEngine
from app.ml.engines.prediction.engine import PredictionEngine
from app.ml.engines.explainability.engine import ExplainabilityEngine
from app.ml.serving.inference import InferenceService

app = FastAPI(title="QuantAlpha AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services
inference_service = None

@app.on_event("startup")
async def startup_event():
    global inference_service
    print("[STARTUP] Initializing ML Engines...")
    
    technical_engine = TechnicalEngine()
    
    # Load PyTorch Weights
    transformer_path = os.path.join(".checkpoints", "transformer_position.pt")
    lstm_path = os.path.join(".checkpoints", "lstm_position.pt")
    if os.path.exists(transformer_path) and os.path.exists(lstm_path):
        technical_engine.load_weights(transformer_path, lstm_path, lookback=60)
        
        # Calibrate scaler with live data for RELIANCE
        try:
            print("[STARTUP] Fetching calibration data from Yahoo Finance...")
            df = yf.download("RELIANCE.NS", period="1y", progress=False)
            if not df.empty:
                df = df.reset_index()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.columns = [str(c).lower() for c in df.columns]
                if "date" in df.columns:
                    df.rename(columns={"date": "trade_date"}, inplace=True)
                else:
                    df.rename(columns={"datetime": "trade_date"}, inplace=True)
                df.set_index("trade_date", inplace=True)
                
                indicators = technical_engine.feature_set.compute({"prices": df}, company_id="RELIANCE", target_date=date.today())
                indicators.reset_index(inplace=True)
                technical_engine.calibrate_scaler(indicators)
                print("[STARTUP] Scaler calibrated successfully.")
        except Exception as e:
            print(f"[STARTUP] Calibration failed: {e}")
    
    engines = {
        EngineType.TECHNICAL: technical_engine
    }
    
    fusion = PredictionEngine()
    xai = ExplainabilityEngine()
    
    inference_service = InferenceService(engines, fusion, xai)
    print("[STARTUP] Inference Service Ready!")

@app.get("/")
def read_root():
    return {"message": "QuantAlpha AI API is running!"}

@app.get("/api/recommend/{symbol}")
async def get_recommendation(symbol: str, mode: str = "POSITION"):
    global inference_service
    
    trading_mode = TradingMode[mode.upper()]
    
    # Inject our live yfinance data into the PyTorch pipeline
    engine = inference_service.engines[EngineType.TECHNICAL]
    original_compute = engine.pipeline.compute
    
    # Fetch live data
    yf_symbol = f"{symbol}.NS"
    df = yf.download(yf_symbol, period="1y", progress=False)
    if df.empty:
        df = yf.download(symbol, period="1y", progress=False)
        
    current_price = 100.0
    atr = 2.5
    
    if not df.empty:
        df = df.reset_index()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower() for c in df.columns]
        
        if "date" in df.columns:
            df.rename(columns={"date": "trade_date"}, inplace=True)
        else:
            df.rename(columns={"datetime": "trade_date"}, inplace=True)
            
        current_price = float(df.iloc[-1]['close'])
        
        df['tr'] = df['high'] - df['low']
        atr = float(df['tr'].rolling(14).mean().iloc[-1])
        
        df.set_index("trade_date", inplace=True)
        live_prices_df = df
    else:
        live_prices_df = pd.DataFrame()
        print(f"Warning: No live data found for {symbol}")
        
    def custom_compute(feature_set, raw_data, company_id, target_date):
        if not live_prices_df.empty:
            return feature_set.compute({"prices": live_prices_df}, company_id=company_id, target_date=target_date)
        return pd.DataFrame()
        
    engine.pipeline.compute = custom_compute
    
    try:
        result = await inference_service.score_stock(
            company_id=symbol,
            target_date=date.today(),
            trading_mode=trading_mode,
            company_symbol=symbol,
            current_price=current_price,
            atr=atr
        )
    finally:
        # Restore original pipeline
        engine.pipeline.compute = original_compute
    
    return result

@app.get("/api/v1/dashboard/snapshot")
async def get_dashboard_snapshot():
    """Provides the full dashboard snapshot requested by the frontend."""
    from datetime import datetime
    
    def get_idx_data(name, symbol):
        df = yf.download(symbol, period="5d", progress=False)
        if len(df) >= 2:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [str(c).lower() for c in df.columns]
            
            prev = float(df['close'].iloc[-2])
            curr = float(df['close'].iloc[-1])
            change = curr - prev
            pct = (change / prev) * 100
            return {"name": name, "value": curr, "change": change, "changePercent": pct}
        return {"name": name, "value": 0, "change": 0, "changePercent": 0}
        
    indices = [
        get_idx_data("Nifty 50", "^NSEI"),
        get_idx_data("Nifty Bank", "^NSEBANK")
    ]
    
    snapshot = {
        "indices": indices,
        "sectors": [
            {"sector": "Technology", "avgChangePercent": 2.5, "topStock": "INFY", "stockCount": 15},
            {"sector": "Energy", "avgChangePercent": 1.1, "topStock": "RELIANCE", "stockCount": 8},
            {"sector": "Banking", "avgChangePercent": -0.8, "topStock": "HDFCBANK", "stockCount": 12},
        ],
        "rankedStocks": {
            "SWING": [],
            "POSITION": [],
            "LONG_TERM": []
        },
        "asOf": datetime.utcnow().isoformat()
    }
    
    # Score our top 2 stocks using LIVE data
    for symbol in ["RELIANCE", "INFY"]:
        try:
            res = await get_recommendation(symbol, mode="POSITION")
            
            # Action logic - safe for our updated frontend that supports SELL/STRONG_BUY
            action_val = res.recommendation.value if hasattr(res.recommendation, 'value') else str(res.recommendation)
            
            stock_data = {
                "stock": {
                    "symbol": symbol,
                    "exchange": "NSE",
                    "companyName": symbol,
                    "sector": "Technology" if symbol == "INFY" else "Energy",
                    "industry": "IT" if symbol == "INFY" else "Refinery",
                    "currentPrice": res.entry_price_high if res.entry_price_high else 2500.0, # Approximate if missing
                    "priceChange": 15.0,
                    "priceChangePercent": 1.5,
                    "marketCap": 1500000,
                    "volume": 2000000
                },
                "engineScores": [
                    {
                        "engine": "TECHNICAL",
                        "score": res.composite_score,
                        "weight": 1.0,
                        "confidence": res.confidence_pct,
                        "summary": f"AI Score: {res.composite_score:.0f}/100 — {action_val}",
                        "lastUpdated": datetime.utcnow().isoformat()
                    }
                ],
                "overallScore": res.composite_score,
                "recommendation": {
                    "action": action_val,
                    "confidence": res.confidence_pct,
                    "mode": "POSITION",
                    "entryZone": {"low": res.entry_price_low, "high": res.entry_price_high},
                    "stopLoss": res.stop_loss,
                    "target": res.targets[0] if res.targets else 0.0,
                    "riskRewardRatio": res.risk_reward_ratio,
                    "rationale": res.rationale or "Model predicted return.",
                    "explainability": [],
                    "generatedAt": datetime.utcnow().isoformat()
                },
                "rank": 1
            }
            snapshot["rankedStocks"]["POSITION"].append(stock_data)
            snapshot["rankedStocks"]["SWING"].append(stock_data)
            snapshot["rankedStocks"]["LONG_TERM"].append(stock_data)
        except Exception as e:
            print(f"Failed to score {symbol}: {e}")
            import traceback
            traceback.print_exc()
            
    # Sort them by score for POSITION
    snapshot["rankedStocks"]["POSITION"].sort(key=lambda x: x["overallScore"], reverse=True)
    for i, stock in enumerate(snapshot["rankedStocks"]["POSITION"]):
        stock["rank"] = i + 1
        
    return snapshot
