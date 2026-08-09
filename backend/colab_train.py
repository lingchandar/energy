
import sys
import os
import pandas as pd
from datetime import date
from app.ml.core.types import TradingMode
from app.ml.engines.technical import TechnicalEngine

def prepare_dataset(df, engine_instance, target_horizon=90):
    print('[PROCESS] Calculating features & target labels for each stock...')
    processed_dfs = []
    for symbol, group in df.groupby('symbol'):
        group = group.copy()
        prices_df = group.set_index('trade_date')
        
        indicators_df = engine_instance.feature_set.compute(
            {'prices': prices_df},
            company_id=str(symbol),
            target_date=date.today()
        )
        
        indicators_df['forward_return'] = (prices_df['close'].shift(-target_horizon) / prices_df['close'] - 1.0) * 100.0
        indicators_df['is_positive'] = (indicators_df['forward_return'] > 0).astype(int)
        indicators_df['holding_days'] = float(target_horizon)
        
        indicators_df.dropna(subset=['forward_return'], inplace=True)
        indicators_df.reset_index(inplace=True)
        processed_dfs.append(indicators_df)
        
    return pd.concat(processed_dfs, ignore_index=True)

def main():
    print('[DOWNLOAD] Loading prices from Parquet file instead of Database...')
    raw_prices = pd.read_parquet('nifty500_prices.parquet')
    print(f'[SUCCESS] Loaded {len(raw_prices)} price rows.')
    
    engine = TechnicalEngine()
    dataset = prepare_dataset(raw_prices, engine, target_horizon=90)
    
    print(f'[SPLIT] Splitting data into training and validation sets...')
    dataset['trade_date'] = pd.to_datetime(dataset['trade_date'])
    
    train_df = dataset[dataset['trade_date'] < '2024-01-01'].copy()
    val_df = dataset[dataset['trade_date'] >= '2024-01-01'].copy()
    
    print(f'[STATS] Training records:   {len(train_df)} rows')
    print(f'[STATS] Validation records: {len(val_df)} rows')
    
    print(f'[START] Starting PyTorch Model Training on NVIDIA GPU...')
    
    result = engine.train(
        training_data=train_df,
        validation_data=val_df,
        trading_mode=TradingMode.POSITION
    )
    
    print('[DONE] TRAINING COMPLETED SUCCESSFULLY!')
    os.makedirs('.checkpoints', exist_ok=True)
    import torch
    torch.save(engine._transformer.state_dict(), '.checkpoints/transformer_position.pt')
    torch.save(engine._lstm.state_dict(), '.checkpoints/lstm_position.pt')
    print('[SAVE] Saved PyTorch model checkpoints to .checkpoints/ folder.')

if __name__ == '__main__':
    main()
