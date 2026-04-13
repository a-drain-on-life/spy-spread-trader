"""
Position management and exit logic.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime


class PositionManager:
    """Manage open positions and determine exits."""

    def __init__(
        self,
        profit_target_pct: float = 0.60,
        stop_loss_multiplier: float = 2.00,
        early_exit_multiplier: float = 1.50,
        time_exit_dte: int = 21,
        delta_breach_put: float = 0.35,
        delta_breach_call: float = 0.30,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize position manager.

        Args:
            profit_target_pct: Take profit at this % of initial credit
            stop_loss_multiplier: Stop loss at this multiple of initial credit
            early_exit_multiplier: Early exit at this multiple of initial credit
            time_exit_dte: Close positions at this DTE
            delta_breach_put: Close if short put delta exceeds this
            delta_breach_call: Close if short call delta exceeds this
            logger: Logger instance
        """
        self.profit_target_pct = profit_target_pct
        self.stop_loss_multiplier = stop_loss_multiplier
        self.early_exit_multiplier = early_exit_multiplier
        self.time_exit_dte = time_exit_dte
        self.delta_breach_put = delta_breach_put
        self.delta_breach_call = delta_breach_call
        self.logger = logger or logging.getLogger(__name__)

    def check_exit(
        self,
        position: Dict,
        current_chain: pd.DataFrame,
        current_date: datetime
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if position should be exited.

        Args:
            position: Position dict with trade details
            current_chain: Current option chain DataFrame
            current_date: Current date

        Returns:
            (should_exit, exit_reason)
        """
        structure = position.get('structure')
        expiry = position.get('expiry')
        credit_open = position.get('credit_open', 0)
        qty = position.get('qty', 1)

        # Calculate DTE
        if isinstance(expiry, str):
            expiry = pd.to_datetime(expiry)

        dte = (expiry.date() - current_date.date()).days

        # Get current prices for legs
        legs = position.get('legs', [])

        try:
            current_value = self._calculate_position_value(legs, current_chain)
        except Exception as e:
            self.logger.error(f"Failed to calculate position value: {e}")
            return False, None

        # PnL calculation
        # For credit spreads: profit when spread value decreases
        # Initial: received credit_open
        # Current: would pay current_value to close
        # PnL = credit_open - current_value
        pnl = (credit_open - current_value) * qty * 100

        # Check profit target
        profit_target = credit_open * self.profit_target_pct * qty * 100
        if pnl >= profit_target:
            return True, 'profit_target'

        # Check early exit (before full stop loss)
        early_exit = -credit_open * self.early_exit_multiplier * qty * 100
        if pnl <= early_exit and dte > 7:  # Only use early exit if >7 DTE remain
            return True, 'early_exit'

        # Check stop loss (final line of defense)
        stop_loss = -credit_open * self.stop_loss_multiplier * qty * 100
        if pnl <= stop_loss:
            return True, 'stop_loss'

        # Check time exit
        if dte <= self.time_exit_dte:
            return True, 'time_exit'

        # Check delta breach
        if structure == 'put_credit_spread':
            delta_breached = self._check_delta_breach_spread(
                legs,
                current_chain,
                'put',
                self.delta_breach_put
            )
            if delta_breached:
                return True, 'delta_breach'

        elif structure == 'iron_condor':
            # Check both sides
            put_breach = self._check_delta_breach_spread(
                [l for l in legs if l['type'] == 'put'],
                current_chain,
                'put',
                self.delta_breach_put
            )
            call_breach = self._check_delta_breach_spread(
                [l for l in legs if l['type'] == 'call'],
                current_chain,
                'call',
                self.delta_breach_call
            )

            if put_breach or call_breach:
                return True, 'delta_breach'

        # No exit trigger
        return False, None

    def _calculate_position_value(
        self,
        legs: List[Dict],
        chain: pd.DataFrame
    ) -> float:
        """
        Calculate current value of position (mid price to close).

        Args:
            legs: List of leg dicts
            chain: Current option chain

        Returns:
            Current spread value (per contract)
        """
        total_value = 0.0

        for leg in legs:
            strike = leg['strike']
            option_type = leg['type']
            action = leg['action']

            # Find option in chain
            option = chain[
                (chain['strike'] == strike) & (chain['type'] == option_type)
            ]

            if option.empty:
                raise ValueError(f"Could not find option {option_type} {strike} in chain")

            mid_price = option.iloc[0]['mid']

            # For closing:
            # If we sold (short), we need to buy back (debit)
            # If we bought (long), we sell to close (credit)
            if action == 'sell':
                total_value += mid_price  # Buy back (debit)
            else:  # buy
                total_value -= mid_price  # Sell to close (credit)

        return total_value

    def _check_delta_breach_spread(
        self,
        legs: List[Dict],
        chain: pd.DataFrame,
        option_type: str,
        threshold: float
    ) -> bool:
        """
        Check if short leg delta exceeds threshold.

        Args:
            legs: Leg dicts for one side of spread
            chain: Current option chain
            option_type: 'call' or 'put'
            threshold: Delta threshold

        Returns:
            True if breached
        """
        # Find short leg
        short_leg = next((l for l in legs if l['action'] == 'sell' and l['type'] == option_type), None)

        if not short_leg:
            return False

        strike = short_leg['strike']

        # Find in chain
        option = chain[
            (chain['strike'] == strike) & (chain['type'] == option_type)
        ]

        if option.empty:
            self.logger.warning(f"Could not find option {option_type} {strike} in chain for delta check")
            return False

        current_delta = abs(option.iloc[0]['delta'])

        return current_delta > threshold

    def calculate_mtm_pnl(
        self,
        position: Dict,
        current_chain: pd.DataFrame
    ) -> Tuple[float, float]:
        """
        Calculate mark-to-market PnL for a position.

        Args:
            position: Position dict
            current_chain: Current option chain

        Returns:
            (pnl_dollars, pnl_pct_of_risk)
        """
        credit_open = position.get('credit_open', 0)
        qty = position.get('qty', 1)
        max_risk = position.get('max_risk', 0)
        legs = position.get('legs', [])

        try:
            current_value = self._calculate_position_value(legs, current_chain)
        except Exception as e:
            self.logger.error(f"Failed to calculate position value: {e}")
            return 0.0, 0.0

        # PnL
        pnl_dollars = (credit_open - current_value) * qty * 100

        # PnL as % of max risk
        total_max_risk = max_risk * qty * 100
        pnl_pct = pnl_dollars / total_max_risk if total_max_risk > 0 else 0.0

        return pnl_dollars, pnl_pct

    def get_position_greeks(
        self,
        position: Dict,
        current_chain: pd.DataFrame
    ) -> Dict:
        """
        Calculate portfolio greeks for a position.

        Args:
            position: Position dict
            current_chain: Current option chain

        Returns:
            Dict with greeks
        """
        legs = position.get('legs', [])
        qty = position.get('qty', 1)

        greeks = {
            'delta': 0.0,
            'gamma': 0.0,
            'theta': 0.0,
            'vega': 0.0,
        }

        for leg in legs:
            strike = leg['strike']
            option_type = leg['type']
            action = leg['action']

            # Find option in chain
            option = chain[(chain['strike'] == strike) & (chain['type'] == option_type)]

            if option.empty:
                continue

            opt = option.iloc[0]

            # Sign based on action
            sign = -1 if action == 'sell' else 1

            # Aggregate greeks (per contract, so multiply by qty * 100)
            greeks['delta'] += sign * opt.get('delta', 0) * qty * 100
            greeks['gamma'] += sign * opt.get('gamma', 0) * qty * 100
            greeks['theta'] += sign * opt.get('theta', 0) * qty * 100
            greeks['vega'] += sign * opt.get('vega', 0) * qty * 100

        return greeks

    def get_portfolio_summary(
        self,
        positions: List[Dict],
        current_chains: Dict[str, pd.DataFrame]
    ) -> Dict:
        """
        Get summary of all open positions.

        Args:
            positions: List of position dicts
            current_chains: Dict of {underlying: chain_df}

        Returns:
            Summary dict
        """
        total_pnl = 0.0
        total_risk = 0.0

        position_details = []

        for pos in positions:
            underlying = pos.get('underlying')
            chain = current_chains.get(underlying)

            if chain is None or chain.empty:
                continue

            pnl, pnl_pct = self.calculate_mtm_pnl(pos, chain)
            total_pnl += pnl

            risk = pos.get('max_risk', 0) * pos.get('qty', 1) * 100
            total_risk += risk

            position_details.append({
                'underlying': underlying,
                'structure': pos.get('structure'),
                'expiry': pos.get('expiry'),
                'qty': pos.get('qty'),
                'pnl': pnl,
                'pnl_pct': pnl_pct,
                'risk': risk,
            })

        summary = {
            'num_positions': len(positions),
            'total_pnl': total_pnl,
            'total_risk': total_risk,
            'avg_pnl_pct': total_pnl / total_risk if total_risk > 0 else 0.0,
            'positions': position_details,
        }

        return summary
