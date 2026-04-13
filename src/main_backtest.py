"""
Main entry point for running backtests.
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd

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
from src.backtest.engine import BacktestEngine
from src.backtest.metrics import PerformanceMetrics


def main():
    """Run backtest."""
    parser = argparse.ArgumentParser(description='Run options trading backtest')
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    parser.add_argument('--start-date', default='2019-01-01', help='Backtest start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', default='2024-12-31', help='Backtest end date (YYYY-MM-DD)')
    parser.add_argument('--underlying', default='SPY', help='Primary underlying symbol')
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
        component='backtest'
    )

    logger.info("="*60)
    logger.info("STARTING BACKTEST")
    logger.info("="*60)

    # Initialize database
    db = Database(config.database.path, echo=config.database.echo)
    db.init_db()

    # Create run record
    from src.common.config import get_config_hash
    run_id = db.create_run(
        mode='backtest',
        config_hash=get_config_hash(config)
    )

    try:
        # Initialize Alpaca client (for data only in backtest)
        if not config.alpaca.api_key or not config.alpaca.api_secret:
            logger.warning("Alpaca credentials not set. Using dummy client.")
            alpaca_client = None
        else:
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

        # Initialize synthetic pricer
        synthetic_pricer = SyntheticOptionPricer(
            risk_free_rate=config.synthetic.risk_free_rate,
            dividend_yields={
                'SPY': config.synthetic.dividend_yield_spy,
                'QQQ': config.synthetic.dividend_yield_qqq,
                'IWM': config.synthetic.dividend_yield_iwm,
            },
            logger=logger
        )

        # Load ML model if available
        ml_predictor = None
        if config.ml.enabled and Path(config.ml.model_path).exists():
            logger.info(f"Loading ML model from {config.ml.model_path}")

            trainer = MLTrainer(None)  # Don't need feature engine for loading
            model, calibrator, feature_names = trainer.load_model(
                Path(config.ml.model_path).parent
            )

            from src.ml.features import FeatureEngine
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
        else:
            logger.warning("ML model not available. Running without ML predictions.")

        # Initialize backtest engine
        engine = BacktestEngine(
            config=config.model_dump(),
            market_data_manager=market_data,
            synthetic_pricer=synthetic_pricer,
            ml_predictor=ml_predictor,
            database=db,
            logger=logger
        )

        # Parse dates
        start_date = pd.to_datetime(args.start_date)
        end_date = pd.to_datetime(args.end_date)

        logger.info(f"Running backtest: {start_date.date()} to {end_date.date()}")
        logger.info(f"Underlying: {args.underlying}")

        # Run backtest
        results = engine.run(
            start_date=start_date,
            end_date=end_date,
            underlying=args.underlying
        )

        # Calculate metrics
        metrics_calc = PerformanceMetrics(logger=logger)
        metrics = metrics_calc.calculate_all_metrics(
            equity_curve=results['equity_curve'],
            trades=results['trades'],
            initial_capital=config.trading.initial_capital
        )

        # Generate report
        report = metrics_calc.generate_report(metrics)
        logger.info("\n" + report)

        # Save results
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_dir = Path(config.artifacts.backtest_dir) / timestamp

        output_dir.mkdir(parents=True, exist_ok=True)

        # Save artifacts
        results['equity_curve'].to_csv(output_dir / 'equity_curve.csv', index=False)
        results['trades'].to_csv(output_dir / 'trades.csv', index=False)

        if 'monthly_returns' in metrics:
            metrics['monthly_returns'].to_csv(output_dir / 'monthly_returns.csv', index=False)

        # Save metrics as JSON
        import json
        metrics_json = {k: v for k, v in metrics.items() if not isinstance(v, pd.DataFrame)}
        with open(output_dir / 'metrics.json', 'w') as f:
            json.dump(metrics_json, f, indent=2, default=str)

        # Save report
        with open(output_dir / 'report.md', 'w') as f:
            f.write(report)

        logger.info(f"\nResults saved to: {output_dir}")

        # End run
        db.end_run(run_id)

        logger.info("="*60)
        logger.info("BACKTEST COMPLETED")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Backtest failed: {e}", exc_info=True)
        db.end_run(run_id)
        raise


if __name__ == '__main__':
    main()
