"""
Multi-leg option order execution.
"""
import uuid
import time
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime

from ..data.alpaca_client import AlpacaClient


class MultiLegOrderExecutor:
    """Execute multi-leg option spread orders."""

    def __init__(
        self,
        alpaca_client: AlpacaClient,
        limit_order_timeout: int = 120,
        max_reprice_attempts: int = 3,
        reprice_tick_improvement: int = 2,
        retry_backoff_base: float = 1.0,
        max_retry_attempts: int = 3,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize multi-leg order executor.

        Args:
            alpaca_client: Alpaca client instance
            limit_order_timeout: Timeout for limit orders in seconds
            max_reprice_attempts: Max attempts to reprice and resubmit
            reprice_tick_improvement: Ticks to improve limit price by
            retry_backoff_base: Exponential backoff base for retries
            max_retry_attempts: Max API retry attempts
            logger: Logger instance
        """
        self.client = alpaca_client
        self.limit_order_timeout = limit_order_timeout
        self.max_reprice_attempts = max_reprice_attempts
        self.reprice_tick_improvement = reprice_tick_improvement
        self.retry_backoff_base = retry_backoff_base
        self.max_retry_attempts = max_retry_attempts
        self.logger = logger or logging.getLogger(__name__)

    def submit_spread_order(
        self,
        spread: Dict,
        qty: int,
        limit_price: Optional[float] = None,
        time_in_force: str = "day"
    ) -> Optional[Dict]:
        """
        Submit a spread order (open position).

        Args:
            spread: Spread dict with legs
            qty: Number of spreads
            limit_price: Limit price (credit for opening, debit for closing)
            time_in_force: Time in force (day, gtc, etc.)

        Returns:
            Order result dict or None
        """
        structure = spread.get('structure')
        legs = spread.get('legs', [])

        self.logger.info(
            f"Submitting {structure} order: qty={qty}, "
            f"limit_price={limit_price}, tif={time_in_force}"
        )

        # Note: Alpaca's options API may require specific formatting for multi-leg orders
        # This is a conceptual implementation that may need adjustment for actual API

        # For now, we'll submit legs individually (NOT IDEAL for production)
        # In a real implementation, you'd use a single multi-leg order if supported

        client_order_id = str(uuid.uuid4())
        orders = []

        try:
            for leg in legs:
                # Construct option symbol (OCC format)
                # Format: UNDERLYING + EXPIRY(YYMMDD) + TYPE(C/P) + STRIKE(8 chars)
                # Example: SPY241220P00450000 = SPY Dec 20 2024 450 Put

                underlying = spread.get('underlying')
                expiry = spread.get('expiry')  # datetime object
                option_type = leg['type'][0].upper()  # 'C' or 'P'
                strike = leg['strike']

                # Format expiry as YYMMDD
                expiry_str = expiry.strftime('%y%m%d')

                # Format strike with 8 digits (including decimals * 1000)
                strike_int = int(strike * 1000)
                strike_str = f"{strike_int:08d}"

                option_symbol = f"{underlying}{expiry_str}{option_type}{strike_str}"

                # Submit order for this leg
                side = "sell" if leg['action'] == 'sell' else "buy"

                # For individual leg orders, use limit prices from the chain
                # In a true multi-leg order, we'd use the spread limit price
                leg_limit_price = leg['ask'] if side == 'buy' else leg['bid']

                order = self.client.submit_order(
                    symbol=option_symbol,
                    qty=qty,
                    side=side,
                    order_type="limit",
                    limit_price=leg_limit_price,
                    time_in_force=time_in_force,
                    client_order_id=f"{client_order_id}_leg{len(orders)}"
                )

                orders.append({
                    'leg': leg,
                    'order': order,
                    'symbol': option_symbol,
                })

                self.logger.info(f"Submitted leg: {side} {option_symbol} @ ${leg_limit_price}")

            # Wait for fills
            filled = self._wait_for_fills(orders, self.limit_order_timeout)

            if not filled:
                self.logger.warning("Orders not filled within timeout. Cancelling...")
                self._cancel_orders(orders)
                return None

            # Calculate actual fill prices
            fill_result = self._get_fill_result(orders, spread, qty)

            return fill_result

        except Exception as e:
            self.logger.error(f"Failed to submit spread order: {e}")
            # Cancel any open orders
            if orders:
                self._cancel_orders(orders)
            return None

    def submit_closing_order(
        self,
        position: Dict,
        current_chain: pd.DataFrame
    ) -> Optional[Dict]:
        """
        Submit order to close an existing position.

        Args:
            position: Position dict
            current_chain: Current option chain for pricing

        Returns:
            Order result dict or None
        """
        legs = position.get('legs', [])
        qty = position.get('qty', 1)

        # To close: reverse each leg
        # If we sold, now we buy back
        # If we bought, now we sell

        closing_legs = []
        for leg in legs:
            closing_leg = leg.copy()
            closing_leg['action'] = 'buy' if leg['action'] == 'sell' else 'sell'
            closing_legs.append(closing_leg)

        closing_spread = {
            'structure': position.get('structure'),
            'underlying': position.get('underlying'),
            'expiry': position.get('expiry'),
            'legs': closing_legs,
        }

        # Submit closing order
        return self.submit_spread_order(closing_spread, qty)

    def _wait_for_fills(
        self,
        orders: List[Dict],
        timeout: int
    ) -> bool:
        """Wait for all orders to fill."""
        start_time = time.time()

        while time.time() - start_time < timeout:
            all_filled = True

            for order_info in orders:
                order = order_info['order']
                order_id = order.id

                # Get order status
                try:
                    updated_order = self.client.get_order(order_id)
                    order_info['order'] = updated_order

                    if updated_order.status not in ['filled']:
                        all_filled = False

                except Exception as e:
                    self.logger.error(f"Failed to get order status: {e}")
                    return False

            if all_filled:
                return True

            time.sleep(1)  # Check every second

        return False

    def _cancel_orders(self, orders: List[Dict]):
        """Cancel all orders."""
        for order_info in orders:
            try:
                order_id = order_info['order'].id
                self.client.cancel_order(order_id)
                self.logger.info(f"Cancelled order {order_id}")
            except Exception as e:
                self.logger.error(f"Failed to cancel order: {e}")

    def _get_fill_result(
        self,
        orders: List[Dict],
        spread: Dict,
        qty: int
    ) -> Dict:
        """Get fill result from orders."""
        total_fill_price = 0.0

        leg_fills = []

        for order_info in orders:
            order = order_info['order']
            leg = order_info['leg']

            fill_price = float(order.filled_avg_price) if hasattr(order, 'filled_avg_price') else 0.0

            # For credit spreads:
            # Selling = credit (positive)
            # Buying = debit (negative)
            if leg['action'] == 'sell':
                total_fill_price += fill_price
            else:
                total_fill_price -= fill_price

            leg_fills.append({
                'leg': leg,
                'fill_price': fill_price,
                'filled_qty': int(order.filled_qty) if hasattr(order, 'filled_qty') else qty,
            })

        result = {
            'success': True,
            'spread': spread,
            'qty': qty,
            'net_fill_price': total_fill_price,  # Per contract
            'total_credit_debit': total_fill_price * qty * 100,  # Total dollars
            'leg_fills': leg_fills,
            'timestamp': datetime.utcnow(),
        }

        return result


# Import pandas for type hint
import pandas as pd
