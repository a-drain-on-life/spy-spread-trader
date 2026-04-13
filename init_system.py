#!/usr/bin/env python
"""
Initialize the trading system.
Creates directories and database schema.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.common.config import load_config, ensure_directories
from src.common.db import Database
from src.common.logging_utils import setup_logging


def main():
    """Initialize system."""
    print("="*60)
    print("Initializing Alpaca Options Trading System")
    print("="*60)

    # Load config
    print("\n1. Loading configuration...")
    try:
        config = load_config('config.yaml')
        print("   ✓ Configuration loaded")
    except Exception as e:
        print(f"   ✗ Failed to load config: {e}")
        return False

    # Create directories
    print("\n2. Creating directories...")
    try:
        ensure_directories(config)
        print("   ✓ Directories created")
    except Exception as e:
        print(f"   ✗ Failed to create directories: {e}")
        return False

    # Initialize database
    print("\n3. Initializing database...")
    try:
        db = Database(config.database.path, echo=False)
        db.init_db()
        print(f"   ✓ Database initialized at {config.database.path}")
    except Exception as e:
        print(f"   ✗ Failed to initialize database: {e}")
        return False

    # Setup logging
    print("\n4. Testing logging...")
    try:
        logger = setup_logging(
            level='INFO',
            log_format='text',
            log_dir=config.logging.log_dir,
            component='init'
        )
        logger.info("Logging system initialized")
        print("   ✓ Logging configured")
    except Exception as e:
        print(f"   ✗ Failed to setup logging: {e}")
        return False

    # Check Alpaca credentials
    print("\n5. Checking Alpaca credentials...")
    import os
    from pathlib import Path

    # Check if .env file exists
    env_file = Path('.env')
    if not env_file.exists():
        print("   ⚠ .env file not found")
        print("     Create one from the template:")
        print("       cp .env.example .env")
        print("     Then edit .env and add your Alpaca API credentials")
    else:
        print("   ✓ .env file found")

    api_key = os.getenv('ALPACA_API_KEY') or config.alpaca.api_key
    api_secret = os.getenv('ALPACA_API_SECRET') or config.alpaca.api_secret

    if api_key and api_secret and api_key != "" and api_secret != "":
        print("   ✓ Alpaca credentials loaded")
        print(f"     API Key: {api_key[:8]}...")

        # Test connection (optional)
        try:
            from src.data.alpaca_client import AlpacaClient
            client = AlpacaClient(api_key, api_secret, paper=True, logger=logger)
            account = client.get_account()
            print(f"   ✓ Connected to Alpaca (Paper)")
            print(f"     Equity: ${float(account.equity):,.2f}")
        except Exception as e:
            print(f"   ⚠ Could not connect to Alpaca: {e}")
            print("     (Credentials may be invalid or API may be down)")
    else:
        print("   ⚠ Alpaca credentials NOT set in .env file")
        print("     Edit .env and add your credentials:")

    print("\n" + "="*60)
    print("System Initialization Complete!")
    print("="*60)

    print("\nNext steps:")
    if not env_file.exists() or not (api_key and api_secret):
        print("  1. Set up Alpaca credentials:")
        print("     cp .env.example .env")
        print("     # Edit .env and add your API keys")
        print("  2. Train ML model:")
    else:
        print("  1. Train ML model:")
    print("     python src/main_train_ml.py --lookback-years 5")
    if not env_file.exists() or not (api_key and api_secret):
        print("  3. Run backtest:")
    else:
        print("  2. Run backtest:")
    print("     python src/main_backtest.py --start-date 2019-01-01 --end-date 2024-12-31")
    if not env_file.exists() or not (api_key and api_secret):
        print("  4. Start paper trading:")
    else:
        print("  3. Start paper trading:")
    print("     python src/main_trade_bot.py --mode paper")
    print("\nFor detailed instructions, see README.md")
    print()

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
