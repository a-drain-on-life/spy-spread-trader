"""
Performance metrics calculation.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging


class PerformanceMetrics:
    """Calculate backtest performance metrics."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        """Initialize performance metrics calculator."""
        self.logger = logger or logging.getLogger(__name__)

    def calculate_all_metrics(
        self,
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
        initial_capital: float
    ) -> Dict:
        """
        Calculate comprehensive performance metrics.

        Args:
            equity_curve: DataFrame with date and equity columns
            trades: DataFrame with trade records
            initial_capital: Starting capital

        Returns:
            Dict with all metrics
        """
        metrics = {}

        # Handle empty equity curve
        if equity_curve.empty or 'equity' not in equity_curve.columns:
            self.logger.warning("Empty equity curve, using initial capital")
            metrics['initial_capital'] = initial_capital
            metrics['final_equity'] = initial_capital
            metrics['total_return'] = 0.0
            metrics['total_pnl'] = 0.0
            metrics['max_drawdown'] = 0.0
            metrics['sharpe_ratio'] = 0.0
            metrics['sortino_ratio'] = 0.0
            metrics['calmar_ratio'] = 0
            return metrics

        # Basic returns
        final_equity = equity_curve['equity'].iloc[-1]
        total_return = (final_equity - initial_capital) / initial_capital
        metrics['initial_capital'] = initial_capital
        metrics['final_equity'] = final_equity
        metrics['total_return'] = total_return
        metrics['total_pnl'] = final_equity - initial_capital

        # Drawdown
        equity_curve['peak'] = equity_curve['equity'].cummax()
        equity_curve['drawdown'] = (equity_curve['equity'] - equity_curve['peak']) / equity_curve['peak']
        max_dd = equity_curve['drawdown'].min()
        metrics['max_drawdown'] = max_dd

        # Returns stats
        equity_curve['daily_return'] = equity_curve['equity'].pct_change()
        daily_returns = equity_curve['daily_return'].dropna()

        if len(daily_returns) > 0:
            metrics['sharpe_ratio'] = self._calculate_sharpe(daily_returns)
            metrics['sortino_ratio'] = self._calculate_sortino(daily_returns)
            metrics['calmar_ratio'] = total_return / abs(max_dd) if max_dd != 0 else 0

        # Trade stats
        if len(trades) > 0:
            metrics['num_trades'] = len(trades)
            metrics['win_rate'] = (trades['pnl'] > 0).sum() / len(trades)
            metrics['avg_win'] = trades[trades['pnl'] > 0]['pnl'].mean() if (trades['pnl'] > 0).any() else 0
            metrics['avg_loss'] = trades[trades['pnl'] < 0]['pnl'].mean() if (trades['pnl'] < 0).any() else 0
            metrics['largest_win'] = trades['pnl'].max()
            metrics['largest_loss'] = trades['pnl'].min()

            if metrics['avg_loss'] != 0:
                metrics['profit_factor'] = abs(metrics['avg_win'] / metrics['avg_loss'])
            else:
                metrics['profit_factor'] = np.inf if metrics['avg_win'] > 0 else 0

            metrics['avg_pnl'] = trades['pnl'].mean()
            metrics['median_pnl'] = trades['pnl'].median()

            # Time in market
            metrics['avg_dte_open'] = trades['dte_open'].mean()
            metrics['avg_days_in_trade'] = (trades['dte_open'] - trades['dte_close']).mean()

        # Monthly returns
        monthly_returns = self._calculate_monthly_returns(equity_curve)
        metrics['monthly_returns'] = monthly_returns

        return metrics

    def _calculate_sharpe(self, returns: pd.Series, risk_free_rate: float = 0.05) -> float:
        """Calculate Sharpe ratio (annualized)."""
        if len(returns) == 0 or returns.std() == 0:
            return 0.0

        excess_returns = returns - (risk_free_rate / 252)
        sharpe = excess_returns.mean() / returns.std() * np.sqrt(252)

        return sharpe

    def _calculate_sortino(self, returns: pd.Series, risk_free_rate: float = 0.05) -> float:
        """Calculate Sortino ratio (annualized)."""
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - (risk_free_rate / 252)
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0

        sortino = excess_returns.mean() / downside_returns.std() * np.sqrt(252)

        return sortino

    def _calculate_monthly_returns(self, equity_curve: pd.DataFrame) -> pd.DataFrame:
        """Calculate monthly returns."""
        monthly = equity_curve.set_index('date').resample('M')['equity'].last()
        monthly_returns = monthly.pct_change()

        monthly_df = pd.DataFrame({
            'month': monthly.index,
            'equity': monthly.values,
            'return': monthly_returns.values
        })

        return monthly_df

    def generate_report(self, metrics: Dict) -> str:
        """Generate human-readable performance report."""
        report = f"""
BACKTEST PERFORMANCE REPORT
===========================

Capital:
  Initial Capital: ${metrics.get('initial_capital', 0):,.2f}
  Final Equity: ${metrics.get('final_equity', 0):,.2f}
  Total P&L: ${metrics.get('total_pnl', 0):,.2f}
  Total Return: {metrics.get('total_return', 0):.2%}

Risk Metrics:
  Max Drawdown: {metrics.get('max_drawdown', 0):.2%}
  Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
  Sortino Ratio: {metrics.get('sortino_ratio', 0):.2f}
  Calmar Ratio: {metrics.get('calmar_ratio', 0):.2f}

Trade Statistics:
  Number of Trades: {metrics.get('num_trades', 0)}
  Win Rate: {metrics.get('win_rate', 0):.2%}
  Avg Win: ${metrics.get('avg_win', 0):,.2f}
  Avg Loss: ${metrics.get('avg_loss', 0):,.2f}
  Largest Win: ${metrics.get('largest_win', 0):,.2f}
  Largest Loss: ${metrics.get('largest_loss', 0):,.2f}
  Profit Factor: {metrics.get('profit_factor', 0):.2f}
  Avg P&L per Trade: ${metrics.get('avg_pnl', 0):,.2f}

Position Metrics:
  Avg DTE at Entry: {metrics.get('avg_dte_open', 0):.1f} days
  Avg Days in Trade: {metrics.get('avg_days_in_trade', 0):.1f} days
"""

        return report
