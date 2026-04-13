"""
ML model inference for live trading.
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, Any
import logging
from datetime import datetime

from .features import FeatureEngine


class MLPredictor:
    """ML predictor for regime classification."""

    def __init__(
        self,
        model: Any,
        calibrator: Optional[Any],
        feature_names: list,
        feature_engine: FeatureEngine,
        high_risk_threshold: float = 0.65,
        medium_risk_threshold: float = 0.45,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize ML predictor.

        Args:
            model: Trained model
            calibrator: Probability calibrator (optional)
            feature_names: List of feature names
            feature_engine: Feature engine instance
            high_risk_threshold: Probability threshold for high risk
            medium_risk_threshold: Probability threshold for medium risk
            logger: Logger instance
        """
        self.model = model
        self.calibrator = calibrator
        self.feature_names = feature_names
        self.feature_engine = feature_engine
        self.high_risk_threshold = high_risk_threshold
        self.medium_risk_threshold = medium_risk_threshold
        self.logger = logger or logging.getLogger(__name__)

    def predict(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Make prediction for current market regime.

        Args:
            daily_df: Daily OHLCV DataFrame (historical data up to today)
            intraday_df: Optional intraday OHLCV DataFrame
            return_features: If True, return feature values

        Returns:
            Dict with prediction results
        """
        # Compute features
        df_with_features = self.feature_engine.compute_all_features(daily_df, intraday_df)

        # Get latest row (most recent data)
        latest_row = df_with_features.iloc[-1]

        # Extract features
        X = latest_row[self.feature_names].values.reshape(1, -1)

        # Check for NaN values
        if np.any(np.isnan(X)):
            self.logger.warning("NaN values in features, using conservative prediction")
            return {
                'probability': 1.0,  # Conservative: assume high risk
                'risk_multiplier': 0.0,
                'risk_level': 'high',
                'trade_allowed': False,
                'features': None,
                'timestamp': datetime.now().isoformat(),
                'warning': 'NaN values in features',
            }

        # Predict probability
        y_pred_proba = self.model.predict_proba(X)[0, 1]

        # Apply calibration if available
        if self.calibrator is not None:
            y_pred_proba_calibrated = self.calibrator.predict(np.array([[y_pred_proba]]))[0]
        else:
            y_pred_proba_calibrated = y_pred_proba

        # Determine risk multiplier
        risk_mult, risk_level, trade_allowed = self._get_risk_multiplier(y_pred_proba_calibrated)

        result = {
            'probability': float(y_pred_proba_calibrated),
            'probability_raw': float(y_pred_proba),
            'risk_multiplier': float(risk_mult),
            'risk_level': risk_level,
            'trade_allowed': trade_allowed,
            'timestamp': datetime.now().isoformat(),
            'latest_date': str(latest_row.name.date()) if hasattr(latest_row.name, 'date') else None,
        }

        if return_features:
            feature_values = dict(zip(self.feature_names, X[0]))
            result['features'] = {k: float(v) for k, v in feature_values.items()}

        return result

    def _get_risk_multiplier(self, probability: float) -> Tuple[float, str, bool]:
        """
        Convert probability to risk multiplier.

        Args:
            probability: Predicted probability of adverse event

        Returns:
            (risk_multiplier, risk_level, trade_allowed)
        """
        if probability >= self.high_risk_threshold:
            return 0.0, 'high', False
        elif probability >= self.medium_risk_threshold:
            return 0.5, 'medium', True
        else:
            return 1.0, 'low', True

    def batch_predict(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Make predictions for all rows in DataFrame (for backtesting).

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Optional intraday OHLCV DataFrame

        Returns:
            DataFrame with prediction columns
        """
        # Compute features
        df_with_features = self.feature_engine.compute_all_features(daily_df, intraday_df)

        # Extract feature matrix
        X = df_with_features[self.feature_names].values

        # Predict probabilities
        y_pred_proba = self.model.predict_proba(X)[:, 1]

        # Apply calibration if available
        if self.calibrator is not None:
            y_pred_proba_calibrated = self.calibrator.predict(y_pred_proba.reshape(-1, 1))
        else:
            y_pred_proba_calibrated = y_pred_proba

        # Determine risk multipliers
        risk_mults = []
        risk_levels = []
        trade_allowed = []

        for prob in y_pred_proba_calibrated:
            mult, level, allowed = self._get_risk_multiplier(prob)
            risk_mults.append(mult)
            risk_levels.append(level)
            trade_allowed.append(allowed)

        # Add to DataFrame
        result = df_with_features.copy()
        result['ml_probability'] = y_pred_proba_calibrated
        result['ml_risk_multiplier'] = risk_mults
        result['ml_risk_level'] = risk_levels
        result['ml_trade_allowed'] = trade_allowed

        return result

    def get_current_regime_summary(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None
    ) -> str:
        """
        Get human-readable summary of current regime.

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Optional intraday OHLCV DataFrame

        Returns:
            Summary string
        """
        prediction = self.predict(daily_df, intraday_df, return_features=True)

        summary = f"""
ML Regime Prediction Summary
============================
Timestamp: {prediction['timestamp']}
Latest Data Date: {prediction['latest_date']}

Risk Assessment:
  Probability of Adverse Event: {prediction['probability']:.2%}
  Risk Level: {prediction['risk_level'].upper()}
  Risk Multiplier: {prediction['risk_multiplier']:.1f}
  Trading Allowed: {'YES' if prediction['trade_allowed'] else 'NO'}

Interpretation:
"""

        if prediction['risk_level'] == 'high':
            summary += "  High risk of volatility expansion or drawdown.\n"
            summary += "  NO NEW POSITIONS ALLOWED.\n"
        elif prediction['risk_level'] == 'medium':
            summary += "  Moderate risk detected.\n"
            summary += "  REDUCE POSITION SIZE by 50%.\n"
            summary += "  Consider wider strikes for additional safety.\n"
        else:
            summary += "  Low risk environment.\n"
            summary += "  NORMAL POSITION SIZING allowed.\n"

        if prediction.get('features'):
            # Show key feature values
            features = prediction['features']
            summary += "\nKey Feature Values:\n"

            # Find most relevant features (returns, vol, drawdown)
            key_features = {
                k: v for k, v in features.items()
                if any(kw in k for kw in ['return', 'vol', 'drawdown', 'atr'])
            }

            for feat, val in sorted(key_features.items())[:10]:
                summary += f"  {feat}: {val:.4f}\n"

        return summary
