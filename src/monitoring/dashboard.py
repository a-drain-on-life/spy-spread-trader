"""
Web dashboard for monitoring live trading.
"""
from flask import Flask, jsonify, render_template_string
import json
from datetime import datetime
from typing import Dict, List, Optional
import logging


class TradingDashboard:
    """Flask-based trading dashboard."""

    def __init__(
        self,
        db,
        host: str = '127.0.0.1',
        port: int = 5000,
        debug: bool = False,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize trading dashboard.

        Args:
            db: Database instance
            host: Host address
            port: Port number
            debug: Flask debug mode
            logger: Logger instance
        """
        self.db = db
        self.host = host
        self.port = port
        self.debug = debug
        self.logger = logger or logging.getLogger(__name__)

        self.app = Flask(__name__)
        self._setup_routes()

    def _setup_routes(self):
        """Setup Flask routes."""

        @self.app.route('/')
        def index():
            """Main dashboard page."""
            return render_template_string(DASHBOARD_HTML)

        @self.app.route('/api/status')
        def api_status():
            """Get current status."""
            return jsonify(self._get_status())

        @self.app.route('/api/positions')
        def api_positions():
            """Get open positions."""
            positions = self.db.get_open_positions()
            return jsonify([self._position_to_dict(p) for p in positions])

        @self.app.route('/api/trades')
        def api_trades():
            """Get recent trades."""
            trades = self.db.get_trades()
            return jsonify([self._trade_to_dict(t) for t in trades[-20:]])

    def _get_status(self) -> Dict:
        """Get system status."""
        return {
            'timestamp': datetime.now().isoformat(),
            'status': 'running',
            'kill_switch_active': self.db.is_kill_switch_active(),
        }

    def _position_to_dict(self, position) -> Dict:
        """Convert position to dict."""
        return {
            'id': position.id,
            'underlying': position.underlying,
            'structure': position.structure,
            'expiry': position.expiry.isoformat() if position.expiry else None,
            'qty': position.qty,
            'mtm_pnl': position.mtm_pnl,
            'open_risk': position.open_risk,
            'dte': position.dte,
        }

    def _trade_to_dict(self, trade) -> Dict:
        """Convert trade to dict."""
        return {
            'id': trade.id,
            'open_ts': trade.open_ts.isoformat() if trade.open_ts else None,
            'close_ts': trade.close_ts.isoformat() if trade.close_ts else None,
            'underlying': trade.underlying,
            'structure': trade.structure,
            'qty': trade.qty,
            'pnl': trade.pnl,
            'exit_reason': trade.exit_reason,
        }

    def run(self):
        """Start dashboard server."""
        self.logger.info(f"Starting dashboard on http://{self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=self.debug)


# Simple HTML dashboard template
DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Options Trading Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        .card { background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; }
        h2 { color: #666; border-bottom: 2px solid #007bff; padding-bottom: 10px; }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background: #f8f9fa; font-weight: bold; }
        .positive { color: #28a745; }
        .negative { color: #dc3545; }
        .status { padding: 5px 10px; border-radius: 4px; display: inline-block; }
        .status.active { background: #28a745; color: white; }
        .status.inactive { background: #dc3545; color: white; }
    </style>
    <script>
        async function updateDashboard() {
            // Fetch status
            const status = await fetch('/api/status').then(r => r.json());
            document.getElementById('status').innerHTML = status.kill_switch_active
                ? '<span class="status inactive">PAUSED</span>'
                : '<span class="status active">ACTIVE</span>';

            // Fetch positions
            const positions = await fetch('/api/positions').then(r => r.json());
            const posTable = document.getElementById('positions');
            posTable.innerHTML = positions.map(p => `
                <tr>
                    <td>${p.underlying}</td>
                    <td>${p.structure}</td>
                    <td>${p.qty}</td>
                    <td>${p.dte}</td>
                    <td class="${p.mtm_pnl >= 0 ? 'positive' : 'negative'}">
                        $${p.mtm_pnl ? p.mtm_pnl.toFixed(2) : '0.00'}
                    </td>
                    <td>$${p.open_risk ? p.open_risk.toFixed(2) : '0.00'}</td>
                </tr>
            `).join('') || '<tr><td colspan="6">No open positions</td></tr>';

            // Fetch trades
            const trades = await fetch('/api/trades').then(r => r.json());
            const tradeTable = document.getElementById('trades');
            tradeTable.innerHTML = trades.slice(-10).reverse().map(t => `
                <tr>
                    <td>${t.close_ts ? new Date(t.close_ts).toLocaleDateString() : 'Open'}</td>
                    <td>${t.underlying}</td>
                    <td>${t.structure}</td>
                    <td class="${t.pnl >= 0 ? 'positive' : 'negative'}">
                        $${t.pnl ? t.pnl.toFixed(2) : '0.00'}
                    </td>
                    <td>${t.exit_reason || 'N/A'}</td>
                </tr>
            `).join('') || '<tr><td colspan="5">No trades</td></tr>';
        }

        // Update every 10 seconds
        setInterval(updateDashboard, 10000);
        updateDashboard();
    </script>
</head>
<body>
    <div class="container">
        <h1>Options Trading Dashboard</h1>

        <div class="card">
            <h2>System Status: <span id="status">Loading...</span></h2>
        </div>

        <div class="card">
            <h2>Open Positions</h2>
            <table>
                <thead>
                    <tr>
                        <th>Symbol</th>
                        <th>Structure</th>
                        <th>Qty</th>
                        <th>DTE</th>
                        <th>P&L</th>
                        <th>Risk</th>
                    </tr>
                </thead>
                <tbody id="positions">
                    <tr><td colspan="6">Loading...</td></tr>
                </tbody>
            </table>
        </div>

        <div class="card">
            <h2>Recent Trades</h2>
            <table>
                <thead>
                    <tr>
                        <th>Close Date</th>
                        <th>Symbol</th>
                        <th>Structure</th>
                        <th>P&L</th>
                        <th>Exit Reason</th>
                    </tr>
                </thead>
                <tbody id="trades">
                    <tr><td colspan="5">Loading...</td></tr>
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""
