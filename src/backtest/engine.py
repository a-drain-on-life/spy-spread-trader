"""
Main backtest simulation engine.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
from pathlib import Path

from ..data.market_data import MarketDataManager
from ..data.options_data import SyntheticOptionPricer
from ..ml.infer import MLPredictor
from ..strategy.regime import RegimeAnalyzer
from ..strategy.construct import SpreadConstructor
from ..strategy.risk import RiskManager, KillSwitchManager
from ..strategy.manage import PositionManager
from ..execution.fills import FillSimulator
from ..backtest.pricing import AssignmentSimulator, ExpirationSettlement
from ..common.time_utils import market_calendar
from ..common.db import Database


class BacktestEngine:
    """Main backtest simulation engine."""

    def __init__(
        self,
        config: Dict,
        market_data_manager: MarketDataManager,
        synthetic_pricer: SyntheticOptionPricer,
        ml_predictor: Optional[MLPredictor],
        database: Database,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize backtest engine.

        Args:
            config: Configuration dict
            market_data_manager: Market data manager
            synthetic_pricer: Synthetic option pricer
            ml_predictor: ML predictor (optional)
            database: Database instance
            logger: Logger instance
        """
        self.config = config
        self.market_data = market_data_manager
        self.synthetic_pricer = synthetic_pricer
        self.ml_predictor = ml_predictor
        self.db = database
        self.logger = logger or logging.getLogger(__name__)

        # Debug: Check entry_days config
        self.logger.info(f"Entry days config: {config['strategy']['entry_days']}")

        # Initialize strategy components
        self.regime_analyzer = RegimeAnalyzer(
            ml_predictor=ml_predictor,
            ml_enabled=config['ml']['enabled'],
            max_realized_vol_for_condor=config['strategy']['condor_conditions']['max_realized_vol'],
            logger=logger
        )

        self.spread_constructor = SpreadConstructor(
            dte_range=tuple(config['strategy']['dte_range']),
            put_short_delta_target=config['strategy']['put_spread']['short_delta_target'],
            put_short_delta_range=tuple(config['strategy']['put_spread']['short_delta_range']),
            call_short_delta_target=config['strategy']['iron_condor']['call_short_delta'],
            logger=logger
        )

        self.risk_manager = RiskManager(
            base_risk_per_trade_pct=config['risk']['base_risk_per_trade_pct'],
            max_total_open_risk_pct=config['risk']['max_total_open_risk_pct'],
            max_risk_per_underlying_pct=config['risk']['max_risk_per_underlying_pct'],
            max_concurrent_positions=config['risk']['max_concurrent_positions'],
            logger=logger
        )

        self.position_manager = PositionManager(
            profit_target_pct=config['strategy']['exits']['profit_target_pct'],
            stop_loss_multiplier=config['strategy']['exits']['stop_loss_multiplier'],
            early_exit_multiplier=config['strategy']['exits']['early_exit_multiplier'],
            time_exit_dte=config['strategy']['exits']['time_exit_dte'],
            delta_breach_put=config['strategy']['exits']['delta_breach_put'],
            delta_breach_call=config['strategy']['exits']['delta_breach_call'],
            logger=logger
        )

        self.fill_simulator = FillSimulator(
            credit_slippage_pct=config['backtest']['fill_model']['credit_slippage_pct'],
            min_tick_slippage=config['backtest']['fill_model']['min_tick_slippage'],
            max_bid_ask_spread_pct=config['backtest']['fill_model']['max_bid_ask_spread_pct'],
            fill_probability=config['backtest']['fill_model']['fill_probability'],
            commission_per_contract=config['backtest']['costs']['commission_per_contract'],
            regulatory_fee_per_contract=config['backtest']['costs']['regulatory_fee_per_contract'],
            base_order_fee=config['backtest']['costs']['base_order_fee'],
            logger=logger
        )

        self.assignment_simulator = AssignmentSimulator(
            enable_assignment_risk=config['backtest']['assignment']['enable_assignment_risk'],
            assignment_dte_threshold=config['backtest']['assignment']['assignment_dte_threshold'],
            assignment_itm_threshold=config['backtest']['assignment']['assignment_itm_threshold'],
            assignment_extrinsic_threshold=config['backtest']['assignment']['assignment_extrinsic_threshold'],
            assignment_stock_slippage_pct=config['backtest']['assignment']['assignment_stock_slippage_pct'],
            logger=logger
        )

        self.expiration_settlement = ExpirationSettlement(logger=logger)

        self.kill_switch = KillSwitchManager(
            max_drawdown_pct=config['risk']['kill_switch']['max_drawdown_pct'],
            pause_days_on_drawdown=config['risk']['kill_switch']['pause_days_on_drawdown'],
            max_daily_loss_pct=config['risk']['kill_switch']['max_daily_loss_pct'],
            pause_days_on_daily_loss=config['risk']['kill_switch']['pause_days_on_daily_loss'],
            logger=logger
        )

        # State
        self.equity = config['trading']['initial_capital']
        self.initial_equity = self.equity
        self.open_positions = []
        self.closed_trades = []
        self.equity_curve = []

    def run(
        self,
        start_date: datetime,
        end_date: datetime,
        underlying: str = 'SPY'
    ) -> Dict:
        """
        Run backtest.

        Args:
            start_date: Backtest start date
            end_date: Backtest end date
            underlying: Primary underlying symbol

        Returns:
            Backtest results dict
        """
        self.logger.info(f"Starting backtest from {start_date.date()} to {end_date.date()}")

        # Fetch historical data (add 100-day lookback for feature calculation)
        data_start = start_date - timedelta(days=150)  # ~100 trading days
        daily_bars = self.market_data.get_daily_bars(underlying, data_start, end_date)
        intraday_bars = self.market_data.get_intraday_bars(
            underlying,
            end_date - timedelta(days=60),
            end_date,
            timeframe=self.config['data']['intraday_timeframe']
        )

        # Get trading days
        trading_days = market_calendar.get_trading_days(start_date, end_date)

        # Main simulation loop
        for current_date in trading_days:
            current_date = pd.to_datetime(current_date)

            self.logger.debug(f"Processing {current_date.date()}")

            # Get market data up to current date
            daily_data_so_far = daily_bars[daily_bars.index.date <= current_date.date()]

            # Need enough history for feature calculation (60d for vol, etc.)
            if len(daily_data_so_far) < 60:
                self.logger.debug(f"Skipping {current_date.date()}: only {len(daily_data_so_far)} days of history")
                continue

            # Get current price
            current_price = daily_data_so_far.iloc[-1]['close']

            # Update kill switch peak
            self.kill_switch.update_peak(self.equity)

            # Check kill switch
            trading_paused, pause_reason = self.kill_switch.is_trading_paused(current_date)

            # Check for exits first
            self._check_exits(current_date, underlying, current_price, daily_data_so_far)

            # Entry logic (on entry days)
            self.logger.debug(f"About to check if {current_date.date()} is entry day")
            is_entry = self._is_entry_day(current_date)
            if is_entry:
                self.logger.debug(f"{current_date.date()} is an entry day")

            if not trading_paused and is_entry:
                self._process_entry(current_date, underlying, current_price, daily_data_so_far, intraday_bars)

            # Record equity
            self.equity_curve.append({
                'date': current_date,
                'equity': self.equity,
                'num_positions': len(self.open_positions),
            })

        # Close any remaining positions at end
        self._close_all_positions(end_date, underlying, daily_bars.iloc[-1]['close'])

        # Compile results
        results = self._compile_results()

        return results

    def _is_entry_day(self, date: datetime) -> bool:
        """Check if today is an entry day."""
        day_name = date.strftime('%A')
        entry_days_list = self.config['strategy']['entry_days']
        result = day_name in entry_days_list

        self.logger.debug(
            f"Check entry: {date.date()} is {day_name}, "
            f"config={entry_days_list}, result={result}"
        )

        return result

    def _process_entry(
        self,
        current_date: datetime,
        underlying: str,
        current_price: float,
        daily_data: pd.DataFrame,
        intraday_data: pd.DataFrame
    ):
        """Process entry logic."""
        self.logger.debug(f"Checking entry for {current_date.date()}")

        # Get ML risk multiplier
        risk_mult, risk_level, ml_details = self.regime_analyzer.get_risk_multiplier(
            daily_data,
            intraday_data
        )

        self.logger.info(
            f"ML risk: level={risk_level}, mult={risk_mult:.1f}, "
            f"prob={ml_details.get('risk_prob', 0):.2%}"
        )

        if risk_mult == 0.0:
            self.logger.info(f"Risk multiplier = 0 (high risk), skipping entry")
            return

        # Determine structure
        structure, struct_details = self.regime_analyzer.determine_structure(
            daily_data,
            intraday_data,
            risk_mult,
            condor_enabled=self.config['strategy']['iron_condor']['enabled']
        )

        self.logger.info(f"Structure: {structure}, details: {struct_details}")

        if structure == 'none':
            self.logger.info("Structure is 'none', skipping entry")
            return

        # Generate option chain
        expiry_date = self._get_next_expiry(current_date)
        if expiry_date is None:
            return

        dte = (expiry_date.date() - current_date.date()).days

        # Calculate realized vol safely (handle insufficient data)
        returns = daily_data['close'].pct_change().dropna()
        if len(returns) >= 20:
            realized_vol_20d = returns.tail(20).std() * np.sqrt(252)
        elif len(returns) >= 5:
            # Use whatever we have but warn
            realized_vol_20d = returns.std() * np.sqrt(252)
            self.logger.debug(f"Only {len(returns)} days for vol calc, using all available")
        else:
            # Default fallback
            realized_vol_20d = 0.20
            self.logger.warning(f"Insufficient data for realized vol, using default 20%")

        # Ensure vol is reasonable
        if pd.isna(realized_vol_20d) or realized_vol_20d <= 0.01:
            realized_vol_20d = 0.20
            self.logger.warning(f"Invalid realized vol, using default 20%")

        self.logger.debug(
            f"Generating chain: spot=${current_price:.2f}, dte={dte}, "
            f"realized_vol={realized_vol_20d:.2%}"
        )

        chain = self.synthetic_pricer.generate_synthetic_chain(
            underlying=underlying,
            spot_price=current_price,
            expiry=expiry_date,
            current_date=current_date,
            realized_vol=realized_vol_20d
        )

        # Construct spread
        if structure == 'put_credit_spread':
            spread = self.spread_constructor.construct_put_credit_spread(
                chain,
                underlying,
                width=self.config['strategy']['put_spread']['width_spy'],
                min_credit_multiplier=self.config['strategy']['put_spread']['min_credit_multiplier']
            )
        elif structure == 'iron_condor':
            spread = self.spread_constructor.construct_iron_condor(
                chain,
                underlying,
                put_width=self.config['strategy']['iron_condor']['put_width'],
                call_width=self.config['strategy']['iron_condor']['call_width'],
                min_total_credit=self.config['strategy']['iron_condor']['min_total_credit']
            )
        else:
            return

        if spread is None:
            self.logger.warning(f"Could not construct {structure} spread")
            return

        self.logger.info(f"Constructed {structure}: {spread}")

        # Size position
        max_risk_per_spread = spread['max_risk']
        qty = self.risk_manager.calculate_position_size(self.equity, max_risk_per_spread, risk_mult)

        self.logger.info(
            f"Position sizing: equity=${self.equity:.2f}, max_risk=${max_risk_per_spread:.2f}, "
            f"risk_mult={risk_mult:.1f}, qty={qty}"
        )

        if qty < 1:
            self.logger.warning(f"Quantity {qty} < 1, skipping trade")
            return

        # Check portfolio risk caps
        new_position = {
            'underlying': underlying,
            'max_risk': max_risk_per_spread,
            'qty': qty,
        }

        allowed, reason = self.risk_manager.check_portfolio_risk_caps(
            self.equity,
            self.open_positions,
            new_position
        )

        if not allowed:
            self.logger.warning(f"Position rejected by risk caps: {reason}")
            return

        self.logger.info(f"Risk caps passed, attempting fill simulation")

        # Simulate fill
        filled, fill_result = self.fill_simulator.simulate_spread_fill(spread, qty, chain)

        self.logger.info(f"Fill result: filled={filled}, result={fill_result}")

        if not filled:
            self.logger.warning(f"Fill simulation rejected: {fill_result}")
            return

        # Open position
        position = {
            'id': len(self.closed_trades) + len(self.open_positions) + 1,
            'open_date': current_date,
            'underlying': underlying,
            'structure': structure,
            'expiry': expiry_date,
            'dte_open': dte,
            'legs': spread['legs'],
            'qty': qty,
            'credit_open': fill_result['credit_filled'],
            'net_credit': fill_result['net_credit'],
            'max_risk': max_risk_per_spread,
            'open_risk': max_risk_per_spread * qty,  # max_risk is already per contract
            'risk_mult': risk_mult,
        }

        self.open_positions.append(position)
        self.logger.info(
            f"Opened {structure} on {underlying}: qty={qty}, "
            f"credit=${fill_result['net_credit']:.2f}, risk=${position['open_risk']:.2f}"
        )

    def _get_next_expiry(self, current_date: datetime) -> Optional[datetime]:
        """Get next option expiry within DTE range."""
        # Generate third Friday of each month for next 6 months
        expiries = []
        for month_offset in range(1, 7):
            year = current_date.year
            month = current_date.month + month_offset
            if month > 12:
                month -= 12
                year += 1

            # Find third Friday
            first_day = datetime(year, month, 1)
            first_friday = first_day + timedelta(days=(4 - first_day.weekday()) % 7)
            third_friday = first_friday + timedelta(weeks=2)

            expiries.append(third_friday)

        # Select within DTE range
        selected = self.spread_constructor.select_expiration(expiries, current_date)
        return selected

    def _check_exits(
        self,
        current_date: datetime,
        underlying: str,
        current_price: float,
        daily_data: pd.DataFrame
    ):
        """Check and process exits."""
        positions_to_close = []

        for position in self.open_positions:
            # Generate current chain
            expiry = position['expiry']
            dte = (expiry.date() - current_date.date()).days

            # Calculate realized vol safely
            returns = daily_data['close'].pct_change().dropna()
            if len(returns) >= 20:
                realized_vol_20d = returns.tail(20).std() * np.sqrt(252)
            elif len(returns) >= 5:
                realized_vol_20d = returns.std() * np.sqrt(252)
            else:
                realized_vol_20d = 0.20

            if pd.isna(realized_vol_20d) or realized_vol_20d <= 0.01:
                realized_vol_20d = 0.20

            chain = self.synthetic_pricer.generate_synthetic_chain(
                underlying=underlying,
                spot_price=current_price,
                expiry=expiry,
                current_date=current_date,
                realized_vol=realized_vol_20d
            )

            # Check exit
            should_exit, exit_reason = self.position_manager.check_exit(
                position,
                chain,
                current_date
            )

            if should_exit:
                positions_to_close.append((position, exit_reason, chain))

        # Close positions
        for position, exit_reason, chain in positions_to_close:
            self._close_position(position, exit_reason, current_date, chain)

    def _close_position(
        self,
        position: Dict,
        exit_reason: str,
        close_date: datetime,
        chain: pd.DataFrame
    ):
        """Close a position."""
        # Simulate closing fill
        filled, close_fill = self.fill_simulator.simulate_closing_fill(position, chain)

        if not filled:
            self.logger.warning("Close fill failed, using estimated cost")
            close_fill = {'total_debit': position['open_risk'] * 0.5}  # Conservative estimate

        # Calculate P&L
        pnl = position['net_credit'] - close_fill['total_debit']
        pnl_pct = pnl / (position['max_risk'] * position['qty'] * 100)

        # Update equity
        self.equity += pnl

        # Record trade
        trade = {
            **position,
            'close_date': close_date,
            'dte_close': (position['expiry'].date() - close_date.date()).days,
            'debit_close': close_fill['total_debit'],
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': exit_reason,
        }

        self.closed_trades.append(trade)
        self.open_positions.remove(position)

        self.logger.info(
            f"Closed position: {exit_reason}, P&L=${pnl:.2f} ({pnl_pct:.1%})"
        )

    def _close_all_positions(self, end_date: datetime, underlying: str, final_price: float):
        """Close all remaining positions at end of backtest."""
        for position in list(self.open_positions):
            # Generate final chain
            chain = self.synthetic_pricer.generate_synthetic_chain(
                underlying=underlying,
                spot_price=final_price,
                expiry=position['expiry'],
                current_date=end_date,
                realized_vol=0.20  # Default
            )

            self._close_position(position, 'backtest_end', end_date, chain)

    def _compile_results(self) -> Dict:
        """Compile backtest results."""
        trades_df = pd.DataFrame(self.closed_trades)
        equity_df = pd.DataFrame(self.equity_curve)

        results = {
            'trades': trades_df,
            'equity_curve': equity_df,
            'final_equity': self.equity,
            'total_return': (self.equity - self.initial_equity) / self.initial_equity,
            'num_trades': len(self.closed_trades),
        }

        return results
