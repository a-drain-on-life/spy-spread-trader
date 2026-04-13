"""
Alert system for monitoring.
"""
import logging
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class AlertManager:
    """Manage alerts and notifications."""

    def __init__(
        self,
        enabled: bool = True,
        channels: List[str] = None,
        thresholds: Optional[Dict] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize alert manager.

        Args:
            enabled: Whether alerts are enabled
            channels: List of alert channels ('console', 'file', 'email', 'discord')
            thresholds: Dict of alert thresholds
            logger: Logger instance
        """
        self.enabled = enabled
        self.channels = channels or ['console', 'file']
        self.thresholds = thresholds or {}
        self.logger = logger or logging.getLogger(__name__)

        self.consecutive_losses = 0

    def send_alert(
        self,
        level: str,
        title: str,
        message: str,
        data: Optional[Dict] = None
    ):
        """
        Send alert through configured channels.

        Args:
            level: Alert level ('info', 'warning', 'error', 'critical')
            title: Alert title
            message: Alert message
            data: Additional data dict
        """
        if not self.enabled:
            return

        alert = {
            'timestamp': datetime.now().isoformat(),
            'level': level,
            'title': title,
            'message': message,
            'data': data or {},
        }

        # Send to channels
        if 'console' in self.channels:
            self._send_to_console(alert)

        if 'file' in self.channels:
            self._send_to_file(alert)

    def _send_to_console(self, alert: Dict):
        """Send alert to console."""
        level = alert['level'].upper()
        print(f"\n{'='*60}")
        print(f"[{level}] {alert['title']}")
        print(f"{alert['message']}")
        print(f"Time: {alert['timestamp']}")
        print(f"{'='*60}\n")

    def _send_to_file(self, alert: Dict):
        """Send alert to file."""
        alert_file = Path('logs/alerts.log')
        alert_file.parent.mkdir(parents=True, exist_ok=True)

        with open(alert_file, 'a') as f:
            f.write(f"{alert['timestamp']} [{alert['level'].upper()}] {alert['title']}: {alert['message']}\n")

    def check_position_loss(self, position: Dict, mtm_pnl: float):
        """Check if position loss exceeds threshold."""
        threshold = self.thresholds.get('position_loss_pct', 0.50)
        max_risk = position.get('max_risk', 0) * position.get('qty', 1) * 100

        if max_risk > 0:
            loss_pct = -mtm_pnl / max_risk

            if loss_pct >= threshold:
                self.send_alert(
                    'warning',
                    'Position Loss Alert',
                    f"Position {position.get('underlying')} {position.get('structure')} "
                    f"down {loss_pct:.1%} (${mtm_pnl:.2f})",
                    data={'position_id': position.get('id'), 'loss_pct': loss_pct}
                )

    def check_daily_loss(self, daily_pnl: float, equity: float):
        """Check if daily loss exceeds threshold."""
        threshold = self.thresholds.get('daily_loss_pct', 0.03)
        daily_loss_pct = -daily_pnl / equity if equity > 0 else 0

        if daily_loss_pct >= threshold:
            self.send_alert(
                'error',
                'Daily Loss Alert',
                f"Daily loss of {daily_loss_pct:.1%} (${daily_pnl:.2f}) exceeds threshold",
                data={'daily_loss_pct': daily_loss_pct}
            )

    def check_consecutive_losses(self, trade_pnl: float):
        """Track consecutive losses."""
        threshold = self.thresholds.get('consecutive_losses', 3)

        if trade_pnl < 0:
            self.consecutive_losses += 1

            if self.consecutive_losses >= threshold:
                self.send_alert(
                    'warning',
                    'Consecutive Losses Alert',
                    f"{self.consecutive_losses} consecutive losing trades detected",
                    data={'consecutive_losses': self.consecutive_losses}
                )
        else:
            self.consecutive_losses = 0

    def send_trade_opened(self, trade: Dict):
        """Send alert for new trade."""
        self.send_alert(
            'info',
            'Trade Opened',
            f"Opened {trade.get('structure')} on {trade.get('underlying')}: "
            f"qty={trade.get('qty')}, credit=${trade.get('net_credit', 0):.2f}",
            data=trade
        )

    def send_trade_closed(self, trade: Dict):
        """Send alert for closed trade."""
        pnl = trade.get('pnl', 0)
        level = 'info' if pnl >= 0 else 'warning'

        self.send_alert(
            level,
            'Trade Closed',
            f"Closed {trade.get('structure')} on {trade.get('underlying')}: "
            f"P&L=${pnl:.2f} ({trade.get('exit_reason')})",
            data=trade
        )

        # Check consecutive losses
        self.check_consecutive_losses(pnl)

    def send_kill_switch_activated(self, reason: str):
        """Send alert for kill switch activation."""
        self.send_alert(
            'critical',
            'KILL SWITCH ACTIVATED',
            f"Trading paused: {reason}",
            data={'reason': reason}
        )
