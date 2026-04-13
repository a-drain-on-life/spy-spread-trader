"""
Option pricing and assignment logic for backtesting.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging
from datetime import datetime


class AssignmentSimulator:
    """Simulate early assignment for American-style options."""

    def __init__(
        self,
        enable_assignment_risk: bool = True,
        assignment_dte_threshold: int = 3,
        assignment_itm_threshold: float = 0.01,
        assignment_extrinsic_threshold: float = 0.05,
        assignment_stock_slippage_pct: float = 0.001,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize assignment simulator.

        Args:
            enable_assignment_risk: Enable assignment simulation
            assignment_dte_threshold: Consider assignment if DTE <= this
            assignment_itm_threshold: Option must be ITM by at least this much
            assignment_extrinsic_threshold: Extrinsic value must be < this for assignment
            assignment_stock_slippage_pct: Slippage on stock liquidation
            logger: Logger instance
        """
        self.enable_assignment_risk = enable_assignment_risk
        self.assignment_dte_threshold = assignment_dte_threshold
        self.assignment_itm_threshold = assignment_itm_threshold
        self.assignment_extrinsic_threshold = assignment_extrinsic_threshold
        self.assignment_stock_slippage_pct = assignment_stock_slippage_pct
        self.logger = logger or logging.getLogger(__name__)

    def check_assignment(
        self,
        position: Dict,
        underlying_price: float,
        option_chain: pd.DataFrame,
        current_date: datetime,
        expiry: datetime
    ) -> Tuple[bool, Optional[str], Optional[Dict]]:
        """
        Check if assignment should occur.

        Args:
            position: Position dict
            underlying_price: Current underlying price
            option_chain: Current option chain
            current_date: Current date
            expiry: Option expiry date

        Returns:
            (assigned, assignment_reason, assignment_details)
        """
        if not self.enable_assignment_risk:
            return False, None, None

        # Calculate DTE
        dte = (expiry.date() - current_date.date()).days

        if dte > self.assignment_dte_threshold:
            return False, None, None

        # Check each short leg
        legs = position.get('legs', [])

        for leg in legs:
            if leg['action'] != 'sell':
                continue  # Only short legs can be assigned

            strike = leg['strike']
            option_type = leg['type']

            # Check if ITM
            if option_type == 'put':
                itm_amount = strike - underlying_price
            else:  # call
                itm_amount = underlying_price - strike

            if itm_amount < self.assignment_itm_threshold:
                continue  # Not sufficiently ITM

            # Get option price to calculate extrinsic value
            option = option_chain[
                (option_chain['strike'] == strike) & (option_chain['type'] == option_type)
            ]

            if option.empty:
                continue

            opt = option.iloc[0]
            option_price = opt['mid']

            # Extrinsic value = option_price - intrinsic_value
            intrinsic_value = max(itm_amount, 0)
            extrinsic_value = option_price - intrinsic_value

            if extrinsic_value < self.assignment_extrinsic_threshold:
                # Assignment triggered
                reason = (
                    f"Assignment: {option_type} strike={strike}, "
                    f"ITM=${itm_amount:.2f}, extrinsic=${extrinsic_value:.2f}, "
                    f"DTE={dte}"
                )

                details = {
                    'leg': leg,
                    'strike': strike,
                    'option_type': option_type,
                    'itm_amount': itm_amount,
                    'extrinsic_value': extrinsic_value,
                    'dte': dte,
                    'underlying_price': underlying_price,
                }

                return True, reason, details

        return False, None, None

    def process_assignment(
        self,
        position: Dict,
        assignment_details: Dict,
        underlying_price_next_open: float
    ) -> Dict:
        """
        Process assignment and calculate impact.

        For a short put assignment:
        - We are assigned long stock at strike price
        - We immediately liquidate at next open (with slippage)
        - We close the long put leg

        Args:
            position: Position dict
            assignment_details: Assignment details from check_assignment
            underlying_price_next_open: Underlying price at next open

        Returns:
            Assignment impact dict
        """
        strike = assignment_details['strike']
        option_type = assignment_details['option_type']
        qty = position.get('qty', 1)

        # Stock position from assignment
        if option_type == 'put':
            # Assigned long stock at strike
            stock_basis = strike
            stock_qty = qty * 100  # 100 shares per contract

            # Liquidate at next open with slippage
            liquidation_price = underlying_price_next_open * (1 - self.assignment_stock_slippage_pct)
            stock_pnl = (liquidation_price - stock_basis) * stock_qty

        else:  # call
            # Assigned short stock at strike
            stock_basis = strike
            stock_qty = -qty * 100

            # Cover at next open with slippage
            cover_price = underlying_price_next_open * (1 + self.assignment_stock_slippage_pct)
            stock_pnl = (stock_basis - cover_price) * abs(stock_qty)

        # Close the long leg (forced liquidation)
        # Find the long leg
        long_leg = next((l for l in position['legs'] if l['action'] == 'buy' and l['type'] == option_type), None)

        long_leg_value = 0.0
        if long_leg:
            # Intrinsic value of long leg at next open
            long_strike = long_leg['strike']
            if option_type == 'put':
                long_intrinsic = max(long_strike - underlying_price_next_open, 0)
            else:  # call
                long_intrinsic = max(underlying_price_next_open - long_strike, 0)

            # Sell long leg at intrinsic (conservative)
            long_leg_value = long_intrinsic * qty * 100

        total_loss = -(stock_pnl + long_leg_value)  # Negative because assignment usually costly

        impact = {
            'stock_pnl': stock_pnl,
            'long_leg_value': long_leg_value,
            'total_assignment_cost': total_loss,
            'underlying_price_at_assignment': assignment_details['underlying_price'],
            'underlying_price_at_liquidation': underlying_price_next_open,
        }

        self.logger.info(
            f"Assignment processed: stock_pnl=${stock_pnl:.2f}, "
            f"long_leg_value=${long_leg_value:.2f}, "
            f"total_cost=${total_loss:.2f}"
        )

        return impact


class ExpirationSettlement:
    """Handle option expiration settlement."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize expiration settlement."""
        self.logger = logger or logging.getLogger(__name__)

    def settle_position(
        self,
        position: Dict,
        underlying_close: float
    ) -> Dict:
        """
        Settle position at expiration.

        Args:
            position: Position dict
            underlying_close: Underlying closing price on expiration

        Returns:
            Settlement dict with P&L
        """
        legs = position.get('legs', [])
        qty = position.get('qty', 1)

        total_settlement_value = 0.0

        leg_values = []

        for leg in legs:
            strike = leg['strike']
            option_type = leg['type']
            action = leg['action']

            # Calculate intrinsic value at expiration
            if option_type == 'put':
                intrinsic_value = max(strike - underlying_close, 0)
            else:  # call
                intrinsic_value = max(underlying_close - strike, 0)

            # If we're short, we owe the intrinsic value
            # If we're long, we receive the intrinsic value
            if action == 'sell':
                leg_value = -intrinsic_value
            else:  # buy
                leg_value = intrinsic_value

            total_settlement_value += leg_value

            leg_values.append({
                'leg': leg,
                'intrinsic_value': intrinsic_value,
                'leg_value': leg_value,
            })

        # Total settlement (per contract)
        settlement_per_contract = total_settlement_value
        total_settlement = settlement_per_contract * qty * 100

        settlement = {
            'underlying_close': underlying_close,
            'settlement_per_contract': settlement_per_contract,
            'total_settlement': total_settlement,
            'leg_values': leg_values,
        }

        self.logger.debug(
            f"Expiration settlement: underlying=${underlying_close:.2f}, "
            f"settlement=${total_settlement:.2f}"
        )

        return settlement
