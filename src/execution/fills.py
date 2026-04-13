"""
Fill simulation and slippage modeling for backtesting.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging


class FillSimulator:
    """Simulate realistic fills for backtesting."""

    def __init__(
        self,
        credit_slippage_pct: float = 0.10,
        min_tick_slippage: int = 1,
        max_bid_ask_spread_pct: float = 0.20,
        fill_probability: float = 1.0,
        commission_per_contract: float = 0.50,
        regulatory_fee_per_contract: float = 0.05,
        base_order_fee: float = 0.0,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize fill simulator.

        Args:
            credit_slippage_pct: Slippage as % of spread width
            min_tick_slippage: Minimum slippage in ticks (1 tick = $0.01)
            max_bid_ask_spread_pct: Skip trade if (ask-bid)/mid > this
            fill_probability: Probability of fill (1.0 = always fill if valid)
            commission_per_contract: Commission per contract
            regulatory_fee_per_contract: Regulatory fees per contract
            base_order_fee: Base fee per order
            logger: Logger instance
        """
        self.credit_slippage_pct = credit_slippage_pct
        self.min_tick_slippage = min_tick_slippage
        self.max_bid_ask_spread_pct = max_bid_ask_spread_pct
        self.fill_probability = fill_probability
        self.commission_per_contract = commission_per_contract
        self.regulatory_fee_per_contract = regulatory_fee_per_contract
        self.base_order_fee = base_order_fee
        self.logger = logger or logging.getLogger(__name__)

    def simulate_spread_fill(
        self,
        spread: Dict,
        qty: int,
        chain: pd.DataFrame
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Simulate fill for a spread order.

        Args:
            spread: Spread dict with legs
            qty: Number of spreads
            chain: Option chain DataFrame

        Returns:
            (filled, fill_result_dict)
        """
        legs = spread.get('legs', [])

        # Check bid-ask spreads for all legs
        for leg in legs:
            option = chain[
                (chain['strike'] == leg['strike']) & (chain['type'] == leg['type'])
            ]

            if option.empty:
                self.logger.warning(f"Leg not found in chain: {leg}")
                return False, None

            opt = option.iloc[0]
            bid = opt['bid']
            ask = opt['ask']
            mid = opt['mid']

            if mid > 0:
                spread_pct = (ask - bid) / mid

                if spread_pct > self.max_bid_ask_spread_pct:
                    self.logger.debug(
                        f"Bid-ask spread too wide: {spread_pct:.2%} > {self.max_bid_ask_spread_pct:.2%}"
                    )
                    return False, None

        # Calculate theoretical credit at mid
        credit_mid = spread.get('credit_mid', 0)

        # Apply slippage
        # For credit spreads: we receive less than mid
        slippage_amount = max(
            credit_mid * self.credit_slippage_pct,
            self.min_tick_slippage * 0.01
        )

        credit_filled = credit_mid - slippage_amount

        # Ensure credit is positive
        if credit_filled <= 0:
            self.logger.debug(f"Credit after slippage is non-positive: {credit_filled}")
            return False, None

        # Simulate fill probability
        if np.random.random() > self.fill_probability:
            self.logger.debug("Fill rejected by probability")
            return False, None

        # Calculate costs
        num_contracts = qty * len(legs)
        commission = self.commission_per_contract * num_contracts
        regulatory_fees = self.regulatory_fee_per_contract * num_contracts
        total_fees = self.base_order_fee + commission + regulatory_fees

        # Net credit after fees
        gross_credit = credit_filled * qty * 100
        net_credit = gross_credit - total_fees

        fill_result = {
            'filled': True,
            'qty': qty,
            'credit_mid': credit_mid,
            'credit_filled': round(credit_filled, 2),
            'slippage': round(slippage_amount, 2),
            'gross_credit': round(gross_credit, 2),
            'fees': round(total_fees, 2),
            'net_credit': round(net_credit, 2),
            'commission': round(commission, 2),
            'regulatory_fees': round(regulatory_fees, 2),
        }

        return True, fill_result

    def simulate_closing_fill(
        self,
        position: Dict,
        chain: pd.DataFrame
    ) -> Tuple[bool, Optional[Dict]]:
        """
        Simulate fill for closing a position.

        Args:
            position: Position dict
            chain: Current option chain

        Returns:
            (filled, fill_result_dict)
        """
        legs = position.get('legs', [])
        qty = position.get('qty', 1)

        # Calculate closing debit (what we pay to close)
        closing_debit = 0.0

        for leg in legs:
            option = chain[
                (chain['strike'] == leg['strike']) & (chain['type'] == leg['type'])
            ]

            if option.empty:
                self.logger.warning(f"Leg not found in chain for closing: {leg}")
                # Use a conservative estimate
                return False, None

            opt = option.iloc[0]
            mid = opt['mid']

            # To close:
            # If we sold (short), we buy back at ask (pay more)
            # If we bought (long), we sell at bid (receive less)
            if leg['action'] == 'sell':
                # Buy back at ask (conservative)
                closing_debit += opt['ask']
            else:
                # Sell at bid (conservative)
                closing_debit -= opt['bid']

        # Apply slippage (pay more to close)
        slippage_amount = abs(closing_debit) * self.credit_slippage_pct
        closing_debit_filled = abs(closing_debit) + slippage_amount

        # Calculate costs
        num_contracts = qty * len(legs)
        commission = self.commission_per_contract * num_contracts
        regulatory_fees = self.regulatory_fee_per_contract * num_contracts
        total_fees = self.base_order_fee + commission + regulatory_fees

        # Total debit (what we pay)
        gross_debit = closing_debit_filled * qty * 100
        total_debit = gross_debit + total_fees

        fill_result = {
            'filled': True,
            'qty': qty,
            'closing_debit_mid': abs(closing_debit),
            'closing_debit_filled': round(closing_debit_filled, 2),
            'gross_debit': round(gross_debit, 2),
            'fees': round(total_fees, 2),
            'total_debit': round(total_debit, 2),
        }

        return True, fill_result

    def calculate_trade_pnl(
        self,
        open_fill: Dict,
        close_fill: Dict
    ) -> Dict:
        """
        Calculate P&L for a complete trade.

        Args:
            open_fill: Fill result from opening
            close_fill: Fill result from closing

        Returns:
            PnL dict
        """
        net_credit_open = open_fill.get('net_credit', 0)
        total_debit_close = close_fill.get('total_debit', 0)

        # PnL = credit received - debit paid
        pnl = net_credit_open - total_debit_close

        pnl_result = {
            'pnl_gross': round(pnl, 2),
            'credit_open': net_credit_open,
            'debit_close': total_debit_close,
            'fees_total': open_fill.get('fees', 0) + close_fill.get('fees', 0),
        }

        return pnl_result
