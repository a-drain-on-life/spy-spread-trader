"""
Position sizing and portfolio risk management.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta


class RiskManager:
    """Manage position sizing and portfolio risk caps."""

    def __init__(
        self,
        base_risk_per_trade_pct: float = 0.0125,
        max_total_open_risk_pct: float = 0.10,
        max_risk_per_underlying_pct: float = 0.06,
        max_concurrent_positions: int = 8,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize risk manager.

        Args:
            base_risk_per_trade_pct: Base risk per trade as % of equity
            max_total_open_risk_pct: Max total portfolio risk as % of equity
            max_risk_per_underlying_pct: Max risk per underlying as % of equity
            max_concurrent_positions: Max number of open positions
            logger: Logger instance
        """
        self.base_risk_per_trade_pct = base_risk_per_trade_pct
        self.max_total_open_risk_pct = max_total_open_risk_pct
        self.max_risk_per_underlying_pct = max_risk_per_underlying_pct
        self.max_concurrent_positions = max_concurrent_positions
        self.logger = logger or logging.getLogger(__name__)

    def calculate_position_size(
        self,
        equity: float,
        max_risk_per_spread: float,
        risk_multiplier: float = 1.0
    ) -> int:
        """
        Calculate position size (number of contracts).

        Args:
            equity: Current equity
            max_risk_per_spread: Maximum loss per spread (in dollars per contract)
            risk_multiplier: ML risk multiplier (0.0, 0.5, or 1.0)

        Returns:
            Number of contracts (qty)
        """
        if risk_multiplier == 0.0:
            return 0

        # Base risk amount
        base_risk_amount = equity * self.base_risk_per_trade_pct * risk_multiplier

        # Calculate qty
        if max_risk_per_spread <= 0:
            self.logger.warning("Max risk per spread is <= 0, cannot size position")
            return 0

        qty = int(np.floor(base_risk_amount / max_risk_per_spread))

        # Ensure at least 1 contract (if risk_multiplier > 0)
        if qty < 1 and risk_multiplier > 0:
            qty = 1

        self.logger.debug(
            f"Position sizing: equity=${equity:.0f}, "
            f"risk_mult={risk_multiplier:.1f}, "
            f"base_risk=${base_risk_amount:.2f}, "
            f"max_risk_per_spread=${max_risk_per_spread:.2f}, "
            f"qty={qty}"
        )

        return qty

    def check_portfolio_risk_caps(
        self,
        equity: float,
        open_positions: List[Dict],
        new_position: Dict
    ) -> Tuple[bool, str]:
        """
        Check if opening a new position would violate risk caps.

        Args:
            equity: Current equity
            open_positions: List of open position dicts
            new_position: Proposed new position dict

        Returns:
            (allowed, reason)
        """
        # Calculate current total risk
        current_total_risk = sum(pos.get('open_risk', 0) for pos in open_positions)

        # Calculate risk by underlying
        risk_by_underlying = {}
        for pos in open_positions:
            underlying = pos.get('underlying')
            if underlying:
                risk_by_underlying[underlying] = risk_by_underlying.get(underlying, 0) + pos.get('open_risk', 0)

        # New position risk (max_risk is already per contract, no need to multiply by 100)
        new_risk = new_position.get('max_risk', 0) * new_position.get('qty', 1)
        new_underlying = new_position.get('underlying')

        # Check max concurrent positions
        if len(open_positions) >= self.max_concurrent_positions:
            return False, f"Max concurrent positions ({self.max_concurrent_positions}) reached"

        # Check total portfolio risk
        total_risk_after = current_total_risk + new_risk
        max_total_risk = equity * self.max_total_open_risk_pct

        if total_risk_after > max_total_risk:
            return False, (
                f"Total portfolio risk would exceed limit: "
                f"${total_risk_after:.0f} > ${max_total_risk:.0f} "
                f"({self.max_total_open_risk_pct:.1%} of equity)"
            )

        # Check risk per underlying
        underlying_risk_after = risk_by_underlying.get(new_underlying, 0) + new_risk
        max_underlying_risk = equity * self.max_risk_per_underlying_pct

        if underlying_risk_after > max_underlying_risk:
            return False, (
                f"Risk for {new_underlying} would exceed limit: "
                f"${underlying_risk_after:.0f} > ${max_underlying_risk:.0f} "
                f"({self.max_risk_per_underlying_pct:.1%} of equity)"
            )

        # All checks passed
        return True, "OK"

    def get_portfolio_risk_summary(
        self,
        equity: float,
        open_positions: List[Dict]
    ) -> Dict:
        """
        Get portfolio risk summary.

        Args:
            equity: Current equity
            open_positions: List of open positions

        Returns:
            Summary dict
        """
        # Total risk
        total_risk = sum(pos.get('open_risk', 0) for pos in open_positions)
        total_risk_pct = total_risk / equity if equity > 0 else 0

        # Risk by underlying
        risk_by_underlying = {}
        for pos in open_positions:
            underlying = pos.get('underlying')
            if underlying:
                risk_by_underlying[underlying] = risk_by_underlying.get(underlying, 0) + pos.get('open_risk', 0)

        # Convert to percentages
        risk_by_underlying_pct = {
            u: r / equity if equity > 0 else 0
            for u, r in risk_by_underlying.items()
        }

        summary = {
            'equity': equity,
            'num_positions': len(open_positions),
            'total_risk': total_risk,
            'total_risk_pct': total_risk_pct,
            'max_total_risk_pct': self.max_total_open_risk_pct,
            'total_risk_utilization': total_risk_pct / self.max_total_open_risk_pct if self.max_total_open_risk_pct > 0 else 0,
            'risk_by_underlying': risk_by_underlying,
            'risk_by_underlying_pct': risk_by_underlying_pct,
            'max_positions': self.max_concurrent_positions,
            'positions_utilization': len(open_positions) / self.max_concurrent_positions if self.max_concurrent_positions > 0 else 0,
        }

        return summary


class KillSwitchManager:
    """Manage kill switch logic."""

    def __init__(
        self,
        max_drawdown_pct: float = 0.12,
        pause_days_on_drawdown: int = 20,
        max_daily_loss_pct: float = 0.04,
        pause_days_on_daily_loss: int = 5,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize kill switch manager.

        Args:
            max_drawdown_pct: Max drawdown before pause
            pause_days_on_drawdown: Days to pause after drawdown trigger
            max_daily_loss_pct: Max daily loss before pause
            pause_days_on_daily_loss: Days to pause after daily loss trigger
            logger: Logger instance
        """
        self.max_drawdown_pct = max_drawdown_pct
        self.pause_days_on_drawdown = pause_days_on_drawdown
        self.max_daily_loss_pct = max_daily_loss_pct
        self.pause_days_on_daily_loss = pause_days_on_daily_loss
        self.logger = logger or logging.getLogger(__name__)

        self.peak_equity = None
        self.pause_until = None
        self.last_trigger_reason = None

    def update_peak(self, equity: float):
        """Update peak equity."""
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity

    def check_drawdown(self, equity: float, current_date: datetime) -> Tuple[bool, Optional[str]]:
        """
        Check if drawdown trigger is hit.

        Args:
            equity: Current equity
            current_date: Current date

        Returns:
            (triggered, reason)
        """
        if self.peak_equity is None:
            self.peak_equity = equity
            return False, None

        drawdown = (equity - self.peak_equity) / self.peak_equity

        if drawdown <= -self.max_drawdown_pct:
            reason = (
                f"Drawdown trigger: {drawdown:.2%} exceeds {-self.max_drawdown_pct:.2%}. "
                f"Pausing trading for {self.pause_days_on_drawdown} days."
            )
            self.pause_until = current_date + timedelta(days=self.pause_days_on_drawdown)
            self.last_trigger_reason = reason
            self.logger.warning(reason)
            return True, reason

        return False, None

    def check_daily_loss(
        self,
        equity_start_of_day: float,
        equity_current: float,
        current_date: datetime
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if daily loss trigger is hit.

        Args:
            equity_start_of_day: Equity at start of day
            equity_current: Current equity
            current_date: Current date

        Returns:
            (triggered, reason)
        """
        if equity_start_of_day <= 0:
            return False, None

        daily_return = (equity_current - equity_start_of_day) / equity_start_of_day

        if daily_return <= -self.max_daily_loss_pct:
            reason = (
                f"Daily loss trigger: {daily_return:.2%} exceeds {-self.max_daily_loss_pct:.2%}. "
                f"Pausing trading for {self.pause_days_on_daily_loss} days."
            )
            self.pause_until = current_date + timedelta(days=self.pause_days_on_daily_loss)
            self.last_trigger_reason = reason
            self.logger.warning(reason)
            return True, reason

        return False, None

    def is_trading_paused(self, current_date: datetime) -> Tuple[bool, Optional[str]]:
        """
        Check if trading is currently paused.

        Args:
            current_date: Current date

        Returns:
            (paused, reason)
        """
        if self.pause_until is not None and current_date < self.pause_until:
            days_remaining = (self.pause_until - current_date).days
            reason = f"Trading paused for {days_remaining} more days. Reason: {self.last_trigger_reason}"
            return True, reason

        return False, None

    def manual_resume(self):
        """Manually resume trading."""
        self.pause_until = None
        self.last_trigger_reason = None
        self.logger.info("Trading manually resumed")

    def get_status(self, current_date: datetime) -> Dict:
        """Get kill switch status."""
        paused, reason = self.is_trading_paused(current_date)

        return {
            'paused': paused,
            'reason': reason,
            'pause_until': self.pause_until.isoformat() if self.pause_until else None,
            'peak_equity': self.peak_equity,
        }
