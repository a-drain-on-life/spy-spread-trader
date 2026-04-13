"""
Main entry point for training ML models.
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.config import load_config, ensure_directories
from src.common.logging_utils import setup_logging
from src.data.alpaca_client import AlpacaClient
from src.data.market_data import MarketDataManager
from src.ml.features import FeatureEngine
from src.ml.train import MLTrainer


def main():
    """Train ML model."""
    parser = argparse.ArgumentParser(description='Train ML regime prediction model')
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    parser.add_argument('--underlying', default='SPY', help='Underlying symbol to train on')
    parser.add_argument('--lookback-years', type=int, help='Years of historical data (default: from config)')
    parser.add_argument('--output-dir', help='Output directory (default: auto-generated)')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    ensure_directories(config)

    # Setup logging
    logger = setup_logging(
        level=config.logging.level,
        log_format=config.logging.format,
        log_dir=config.logging.log_dir,
        component='ml_training'
    )

    logger.info("="*60)
    logger.info("STARTING ML MODEL TRAINING")
    logger.info("="*60)

    try:
        # Initialize Alpaca client
        if not config.alpaca.api_key or not config.alpaca.api_secret:
            logger.error("Alpaca credentials required for fetching training data")
            sys.exit(1)

        alpaca_client = AlpacaClient(
            api_key=config.alpaca.api_key,
            api_secret=config.alpaca.api_secret,
            paper=True,
            logger=logger
        )

        # Initialize market data manager
        market_data = MarketDataManager(
            alpaca_client=alpaca_client,
            cache_dir=config.data.cache_dir,
            cache_enabled=config.data.cache_enabled,
            logger=logger
        )

        # Fetch historical data
        lookback_years = args.lookback_years or config.ml.training.lookback_years
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_years * 365)

        logger.info(f"Fetching {lookback_years} years of data for {args.underlying}")
        logger.info(f"Date range: {start_date.date()} to {end_date.date()}")

        daily_bars = market_data.get_daily_bars(
            symbol=args.underlying,
            start_date=start_date,
            end_date=end_date,
            use_cache=True
        )

        # Fetch intraday data for the full training period
        # Alpaca has intraday data back to 2016 for equities
        logger.info(
            f"Fetching intraday data from {start_date.date()} to {end_date.date()} "
            f"({(end_date - start_date).days} days)"
        )

        try:
            intraday_bars = market_data.get_intraday_bars(
                symbol=args.underlying,
                start_date=start_date,
                end_date=end_date,
                timeframe=config.data.intraday_timeframe,
                use_cache=True
            )

            if len(intraday_bars) == 0:
                logger.warning("No intraday data returned. Using high-low fallback.")
        except Exception as e:
            logger.warning(
                f"Failed to fetch intraday data: {e}. "
                f"Using high-low range fallback for intraday volatility features."
            )
            intraday_bars = pd.DataFrame()

        logger.info(f"Fetched {len(daily_bars)} daily bars and {len(intraday_bars)} intraday bars")

        # Initialize feature engine
        feature_engine = FeatureEngine(
            return_periods=config.ml.features.return_periods,
            realized_vol_periods=config.ml.features.realized_vol_periods,
            atr_period=config.ml.features.atr_period,
            trend_smas=config.ml.features.trend_smas,
            momentum_windows=config.ml.features.momentum_windows,
            intraday_vol_periods=config.ml.features.intraday_vol_periods,
            vol_of_vol_window=config.ml.features.vol_of_vol_window,
            drawdown_periods=config.ml.features.drawdown_periods,
            logger=logger
        )

        # Compute features
        logger.info("Computing features...")
        df_with_features = feature_engine.compute_all_features(daily_bars, intraday_bars)

        # Create target labels
        logger.info("Creating target labels...")
        df_with_target = feature_engine.create_target(
            df_with_features,
            horizon_days=config.ml.target.horizon_days,
            drawdown_threshold=config.ml.target.drawdown_threshold,
            vol_percentile=config.ml.target.vol_percentile,
            vol_lookback_days=config.ml.target.vol_lookback_days
        )

        # Prepare training data
        X, y, feature_names = feature_engine.prepare_training_data(
            df_with_target,
            dropna=True
        )

        logger.info(f"Training data prepared: {len(X)} samples, {len(feature_names)} features")
        logger.info(f"Target distribution: 0={sum(y==0)}, 1={sum(y==1)}")

        # Data usage summary
        logger.info(f"\nData Summary:")
        logger.info(f"  Raw daily bars: {len(daily_bars)}")
        logger.info(f"  After feature engineering: {len(df_with_features)}")
        logger.info(f"  Valid training samples: {len(X)}")
        logger.info(f"  Data retention: {len(X)/len(daily_bars)*100:.1f}%")

        # Initialize trainer
        trainer = MLTrainer(
            feature_engine=feature_engine,
            logger=logger
        )

        # Train with walk-forward validation
        logger.info("Training model with walk-forward validation...")
        training_results = trainer.train_with_walk_forward(
            X=X,
            y=y,
            initial_train_years=config.ml.training.initial_train_years,
            validation_months=config.ml.training.validation_months,
            roll_forward_months=config.ml.training.roll_forward_months,
            calibrate=True
        )

        # Print results
        logger.info("\nTraining Results:")
        logger.info(f"Number of folds: {training_results['n_folds']}")
        logger.info("\nAverage Metrics:")
        for metric, value in training_results['avg_metrics'].items():
            logger.info(f"  {metric}: {value:.4f}")

        # Feature importance
        importance_df = trainer.get_feature_importance(
            training_results['model'],
            feature_names,
            top_n=20
        )
        logger.info("\nTop 20 Important Features:")
        logger.info(importance_df.to_string(index=False))

        # Save model
        if args.output_dir:
            output_dir = args.output_dir
        else:
            output_dir = config.artifacts.ml_dir

        model_dir = trainer.save_model(
            result=training_results,
            feature_names=feature_names,
            output_dir=output_dir
        )

        logger.info(f"\nModel saved to: {model_dir}")

        logger.info("="*60)
        logger.info("ML TRAINING COMPLETED")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
