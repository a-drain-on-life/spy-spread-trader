"""
Main entry point for live/paper trading bot.
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime
import time
import schedule

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.config import load_config, ensure_directories
from src.common.logging_utils import setup_logging
from src.common.db import Database
from src.data.alpaca_client import AlpacaClient
from src.data.market_data import MarketDataManager
from src.data.options_data import SyntheticOptionPricer
from src.ml.train import MLTrainer
from src.ml.infer import MLPredictor
from src.ml.features import FeatureEngine
from src.monitoring.alerts import AlertManager


def main():
    """Run live/paper trading bot."""
    parser = argparse.ArgumentParser(description='Run options trading bot')
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    parser.add_argument('--mode', choices=['paper', 'live'], help='Trading mode (overrides config)')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    ensure_directories(config)

    # Override mode if specified
    if args.mode:
        config.trading.mode = args.mode

    # Setup logging
    logger = setup_logging(
        level=config.logging.level,
        log_format=config.logging.format,
        log_dir=config.logging.log_dir,
        component='trading_bot'
    )

    logger.info("="*60)
    logger.info(f"STARTING TRADING BOT ({config.trading.mode.upper()} MODE)")
    logger.info("="*60)

    # Safety check for live trading
    if config.trading.mode == 'live':
        logger.warning("LIVE TRADING MODE ENABLED!")
        response = input("Are you sure you want to run in LIVE mode? Type 'YES' to confirm: ")
        if response != 'YES':
            logger.info("Live trading cancelled")
            sys.exit(0)

    # Initialize database
    db = Database(config.database.path, echo=config.database.echo)
    db.init_db()

    # Create run record
    from src.common.config import get_config_hash
    run_id = db.create_run(
        mode=config.trading.mode,
        config_hash=get_config_hash(config)
    )

    try:
        # Initialize Alpaca client
        if not config.alpaca.api_key or not config.alpaca.api_secret:
            logger.error("Alpaca credentials required")
            sys.exit(1)

        alpaca_client = AlpacaClient(
            api_key=config.alpaca.api_key,
            api_secret=config.alpaca.api_secret,
            paper=(config.trading.mode == 'paper'),
            logger=logger
        )

        # Verify account
        account = alpaca_client.get_account()
        logger.info(f"Connected to Alpaca account")
        logger.info(f"  Equity: ${float(account.equity):,.2f}")
        logger.info(f"  Buying Power: ${float(account.buying_power):,.2f}")

        # Initialize components
        market_data = MarketDataManager(
            alpaca_client=alpaca_client,
            cache_dir=config.data.cache_dir,
            cache_enabled=config.data.cache_enabled,
            logger=logger
        )

        alert_manager = AlertManager(
            enabled=config.monitoring.alerts.enabled,
            channels=config.monitoring.alerts.channels,
            thresholds=config.monitoring.alerts.thresholds.model_dump(),
            logger=logger
        )

        # Load ML model
        ml_predictor = None
        if config.ml.enabled:
            if not Path(config.ml.model_path).exists():
                logger.error(f"ML model not found at {config.ml.model_path}")
                logger.error("Please train a model first using main_train_ml.py")
                sys.exit(1)

            logger.info(f"Loading ML model from {config.ml.model_path}")

            trainer = MLTrainer(None)
            model, calibrator, feature_names = trainer.load_model(
                Path(config.ml.model_path).parent
            )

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

            ml_predictor = MLPredictor(
                model=model,
                calibrator=calibrator,
                feature_names=feature_names,
                feature_engine=feature_engine,
                high_risk_threshold=config.ml.risk_thresholds.high_risk_prob,
                medium_risk_threshold=config.ml.risk_thresholds.medium_risk_prob,
                logger=logger
            )

            logger.info("ML model loaded successfully")

        # Define scheduled tasks
        def premarket_prep():
            """Pre-market data preparation."""
            logger.info("Running pre-market prep...")
            # Update cache, fetch latest data
            # (Implementation would fetch data for the day)

        def compute_ml_signal():
            """Compute ML risk signal for the day."""
            if ml_predictor is None:
                return

            logger.info("Computing ML risk signal...")
            # (Implementation would fetch data and compute prediction)

        def check_entries():
            """Check for entry opportunities."""
            logger.info("Checking for entry opportunities...")
            # (Implementation would run entry logic)

        def monitor_positions():
            """Monitor open positions and check exits."""
            logger.info("Monitoring positions...")
            # (Implementation would check exits)

        def end_of_day_tasks():
            """End of day tasks."""
            logger.info("Running end-of-day tasks...")
            # Save state, update metrics

        # Schedule tasks
        schedule.every().day.at(config.live.schedule.premarket_prep_time).do(premarket_prep)
        schedule.every().day.at(config.live.schedule.ml_inference_time).do(compute_ml_signal)

        # Entry checks on configured days
        for day in config.strategy.entry_days:
            schedule_obj = getattr(schedule.every(), day.lower())
            schedule_obj.at(config.live.schedule.entry_check_time).do(check_entries)

        # Position monitoring every N seconds during market hours
        # (Would need to check if market is open first)

        schedule.every().day.at(config.live.schedule.eod_check_time).do(end_of_day_tasks)

        logger.info("Trading bot started. Press Ctrl+C to stop.")
        logger.info(f"Scheduled tasks:")
        for job in schedule.get_jobs():
            logger.info(f"  {job}")

        # Main loop
        while True:
            schedule.run_pending()
            time.sleep(1)

    except KeyboardInterrupt:
        logger.info("\nShutting down trading bot...")
        db.end_run(run_id)
        logger.info("Trading bot stopped")

    except Exception as e:
        logger.error(f"Trading bot failed: {e}", exc_info=True)
        alert_manager.send_alert(
            'critical',
            'Trading Bot Crashed',
            f"Bot crashed with error: {e}"
        )
        db.end_run(run_id)
        raise


if __name__ == '__main__':
    main()
