"""
Regime determination combining ML predictions and deterministic filters.
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
import logging
from datetime import datetime

from ..ml.infer import MLPredictor


class RegimeAnalyzer:
    """Determine market regime and trade eligibility."""

    def __init__(
        self,
        ml_predictor: Optional[MLPredictor],
        ml_enabled: bool = True,
        max_realized_vol_for_condor: float = 0.18,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize regime analyzer.

        Args:
            ml_predictor: ML predictor instance (optional)
            ml_enabled: Whether to use ML predictions
            max_realized_vol_for_condor: Max realized vol for iron condor eligibility
            logger: Logger instance
        """
        self.ml_predictor = ml_predictor
        self.ml_enabled = ml_enabled and ml_predictor is not None
        self.max_realized_vol_for_condor = max_realized_vol_for_condor
        self.logger = logger or logging.getLogger(__name__)

    def get_risk_multiplier(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None
    ) -> Tuple[float, str, Dict]:
        """
        Get risk multiplier from ML model.

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Optional intraday OHLCV DataFrame

        Returns:
            (risk_multiplier, risk_level, details_dict)
        """
        if not self.ml_enabled or self.ml_predictor is None:
            # No ML: default to normal risk
            return 1.0, 'normal', {'ml_enabled': False}

        try:
            prediction = self.ml_predictor.predict(daily_df, intraday_df)

            return (
                prediction['risk_multiplier'],
                prediction['risk_level'],
                prediction
            )

        except Exception as e:
            self.logger.error(f"ML prediction failed: {e}. Using conservative default.")
            # On error: conservative approach (no new trades)
            return 0.0, 'error', {'error': str(e)}

    def check_condor_eligibility(
        self,
        daily_df: pd.DataFrame,
        require_neutral_trend: bool = True
    ) -> Tuple[bool, Dict]:
        """
        Check if iron condor is eligible based on volatility and trend.

        Args:
            daily_df: Daily OHLCV DataFrame
            require_neutral_trend: Require neutral trend

        Returns:
            (eligible, details_dict)
        """
        details = {}

        # Get latest data
        latest = daily_df.iloc[-1]

        # Check realized vol (20-day)
        log_returns = np.log(daily_df['close'] / daily_df['close'].shift(1))
        realized_vol_20d = log_returns.tail(20).std() * np.sqrt(252)

        details['realized_vol_20d'] = float(realized_vol_20d)
        details['max_vol_threshold'] = self.max_realized_vol_for_condor

        vol_ok = realized_vol_20d < self.max_realized_vol_for_condor

        # Check trend (price between 20d and 80d SMA)
        trend_ok = True
        if require_neutral_trend:
            sma_20 = daily_df['close'].tail(20).mean()
            sma_80 = daily_df['close'].tail(80).mean()
            current_price = latest['close']

            details['sma_20'] = float(sma_20)
            details['sma_80'] = float(sma_80)
            details['current_price'] = float(current_price)

            # Neutral = price between SMAs
            trend_ok = (sma_20 <= current_price <= sma_80) or (sma_80 <= current_price <= sma_20)

            details['trend_neutral'] = trend_ok

        eligible = vol_ok and trend_ok

        details['eligible'] = eligible

        return eligible, details

    def determine_structure(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame],
        risk_multiplier: float,
        condor_enabled: bool = True,
        require_neutral_trend: bool = True
    ) -> Tuple[str, Dict]:
        """
        Determine which option structure to use.

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Optional intraday OHLCV DataFrame
            risk_multiplier: ML risk multiplier
            condor_enabled: Whether iron condors are enabled
            require_neutral_trend: Require neutral trend for condors

        Returns:
            (structure, details_dict)
            structure: 'put_credit_spread', 'iron_condor', or 'none'
        """
        details = {}

        # If risk multiplier is 0, no trades allowed
        if risk_multiplier == 0.0:
            return 'none', {'reason': 'risk_multiplier_zero'}

        # Check if iron condor is eligible
        if condor_enabled and risk_multiplier == 1.0:
            condor_eligible, condor_details = self.check_condor_eligibility(
                daily_df,
                require_neutral_trend
            )
            details['condor_check'] = condor_details

            if condor_eligible:
                return 'iron_condor', details

        # Default to put credit spread
        return 'put_credit_spread', details

    def get_regime_summary(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None
    ) -> str:
        """Get human-readable regime summary."""
        risk_mult, risk_level, ml_details = self.get_risk_multiplier(daily_df, intraday_df)

        structure, struct_details = self.determine_structure(
            daily_df,
            intraday_df,
            risk_mult,
            condor_enabled=True
        )

        summary = f"""
Market Regime Summary
=====================
Date: {daily_df.index[-1].date() if hasattr(daily_df.index[-1], 'date') else 'N/A'}

ML Risk Assessment:
  Risk Level: {risk_level.upper()}
  Risk Multiplier: {risk_mult:.1f}
  Trade Allowed: {'YES' if risk_mult > 0 else 'NO'}

Recommended Structure: {structure.upper().replace('_', ' ')}
"""

        if 'condor_check' in struct_details:
            cc = struct_details['condor_check']
            summary += f"""
Iron Condor Eligibility:
  Realized Vol (20d): {cc.get('realized_vol_20d', 0):.2%}
  Max Vol Threshold: {cc.get('max_vol_threshold', 0):.2%}
  Trend Neutral: {cc.get('trend_neutral', False)}
  Eligible: {cc.get('eligible', False)}
"""

        return summary
