"""
Feature engineering for ML regime model.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging
from scipy import stats


class FeatureEngine:
    """Feature engineering for volatility expansion prediction."""

    def __init__(
        self,
        return_periods: List[int] = [1, 2, 5, 10],
        realized_vol_periods: List[int] = [10, 20, 60],
        atr_period: int = 14,
        trend_smas: List[int] = [20, 80],
        momentum_windows: List[int] = [20, 60],
        intraday_vol_periods: List[int] = [10, 20],
        vol_of_vol_window: int = 60,
        drawdown_periods: List[int] = [20, 60],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize feature engine.

        Args:
            return_periods: Lookback periods for returns
            realized_vol_periods: Windows for realized volatility
            atr_period: ATR period
            trend_smas: SMA periods for trend
            momentum_windows: Windows for momentum slope
            intraday_vol_periods: Lookback for intraday vol
            vol_of_vol_window: Window for vol-of-vol
            drawdown_periods: Windows for drawdown
            logger: Logger instance
        """
        self.return_periods = return_periods
        self.realized_vol_periods = realized_vol_periods
        self.atr_period = atr_period
        self.trend_smas = trend_smas
        self.momentum_windows = momentum_windows
        self.intraday_vol_periods = intraday_vol_periods
        self.vol_of_vol_window = vol_of_vol_window
        self.drawdown_periods = drawdown_periods
        self.logger = logger or logging.getLogger(__name__)

    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute lagged returns."""
        result = df.copy()

        for period in self.return_periods:
            col_name = f'return_{period}d'
            result[col_name] = df['close'].pct_change(periods=period)

        return result

    def compute_realized_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute realized volatility over multiple windows."""
        result = df.copy()

        # Log returns
        log_returns = np.log(df['close'] / df['close'].shift(1))

        for period in self.realized_vol_periods:
            col_name = f'realized_vol_{period}d'
            result[col_name] = log_returns.rolling(window=period).std() * np.sqrt(252)

        return result

    def compute_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute ATR as percentage of price."""
        result = df.copy()

        high = df['high']
        low = df['low']
        close_prev = df['close'].shift(1)

        tr1 = high - low
        tr2 = abs(high - close_prev)
        tr3 = abs(low - close_prev)

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=self.atr_period).mean()

        result['atr_pct'] = (atr / df['close']) * 100

        return result

    def compute_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute trend-based features."""
        result = df.copy()

        for sma_period in self.trend_smas:
            sma_col = f'sma_{sma_period}d'
            result[sma_col] = df['close'].rolling(window=sma_period).mean()

            # Distance from SMA as percentage
            dist_col = f'dist_from_sma_{sma_period}d'
            result[dist_col] = ((df['close'] - result[sma_col]) / result[sma_col]) * 100

        return result

    def compute_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum slope features."""
        result = df.copy()

        log_price = np.log(df['close'])

        for window in self.momentum_windows:
            col_name = f'momentum_slope_{window}d'

            # Linear regression slope over window
            slopes = []
            for i in range(len(df)):
                if i < window - 1:
                    slopes.append(np.nan)
                else:
                    y = log_price.iloc[i - window + 1:i + 1].values
                    x = np.arange(window)
                    if len(y) == window and not np.any(np.isnan(y)):
                        slope, _ = np.polyfit(x, y, 1)
                        # Annualize slope
                        slopes.append(slope * 252)
                    else:
                        slopes.append(np.nan)

            result[col_name] = slopes

        return result

    def compute_intraday_volatility(
        self,
        daily_df: pd.DataFrame,
        intraday_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute intraday volatility features.

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Intraday (e.g., 15min) OHLCV DataFrame

        Returns:
            Daily DataFrame with intraday vol features
        """
        result = daily_df.copy()

        # Check if intraday data covers sufficient date range
        # If intraday data is less than 80% of daily data range, use fallback
        use_fallback = False
        if intraday_df.empty:
            use_fallback = True
        else:
            daily_date_range = (daily_df.index.max() - daily_df.index.min()).days
            intraday_date_range = (intraday_df.index.max() - intraday_df.index.min()).days
            coverage = intraday_date_range / daily_date_range if daily_date_range > 0 else 0

            if coverage < 0.8:
                self.logger.warning(
                    f"Intraday data coverage is only {coverage:.1%} of daily data range "
                    f"({intraday_date_range} days vs {daily_date_range} days). "
                    f"Using high-low range fallback for intraday volatility features. "
                    f"This may indicate an API issue or incomplete data fetch."
                )
                use_fallback = True

        if use_fallback:
            # Fallback: use daily high-low range
            for period in self.intraday_vol_periods:
                col_name = f'intraday_vol_{period}d'
                hl_range = (daily_df['high'] - daily_df['low']) / daily_df['close']
                result[col_name] = hl_range.rolling(window=period).mean() * np.sqrt(252)
            return result

        # Compute intraday realized vol for each day
        intraday_df = intraday_df.copy()
        intraday_df['date'] = intraday_df.index.date

        daily_intraday_vol = []

        for date in daily_df.index.date:
            day_data = intraday_df[intraday_df['date'] == date]

            if len(day_data) > 1:
                # Compute intraday log returns
                intraday_returns = np.log(day_data['close'] / day_data['close'].shift(1)).dropna()
                if len(intraday_returns) > 0:
                    # Annualize assuming 390 trading minutes per day
                    bars_per_day = len(day_data)
                    vol = intraday_returns.std() * np.sqrt(bars_per_day * 252)
                else:
                    vol = np.nan
            else:
                vol = np.nan

            daily_intraday_vol.append(vol)

        result['intraday_vol_daily'] = daily_intraday_vol

        # Rolling averages
        for period in self.intraday_vol_periods:
            col_name = f'intraday_vol_{period}d'
            result[col_name] = result['intraday_vol_daily'].rolling(window=period).mean()

        result = result.drop(columns=['intraday_vol_daily'])

        return result

    def compute_vol_of_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute volatility of volatility."""
        result = df.copy()

        # Use shortest realized vol period
        base_vol_col = f'realized_vol_{self.realized_vol_periods[0]}d'

        if base_vol_col in df.columns:
            vol_of_vol = df[base_vol_col].rolling(window=self.vol_of_vol_window).std()
            result['vol_of_vol'] = vol_of_vol

        return result

    def compute_drawdown(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute maximum drawdown over windows."""
        result = df.copy()

        for period in self.drawdown_periods:
            col_name = f'drawdown_{period}d'
            rolling_max = df['close'].rolling(window=period, min_periods=1).max()
            drawdown = (df['close'] - rolling_max) / rolling_max
            result[col_name] = drawdown

        return result

    def compute_all_features(
        self,
        daily_df: pd.DataFrame,
        intraday_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute all features.

        Args:
            daily_df: Daily OHLCV DataFrame
            intraday_df: Optional intraday OHLCV DataFrame

        Returns:
            DataFrame with all features
        """
        self.logger.info("Computing features...")

        result = daily_df.copy()

        # Returns
        result = self.compute_returns(result)

        # Realized volatility
        result = self.compute_realized_volatility(result)

        # ATR
        result = self.compute_atr(result)

        # Trend
        result = self.compute_trend_features(result)

        # Momentum
        result = self.compute_momentum(result)

        # Intraday volatility
        if intraday_df is not None and not intraday_df.empty:
            result = self.compute_intraday_volatility(result, intraday_df)
        else:
            # Fallback without intraday data
            for period in self.intraday_vol_periods:
                col_name = f'intraday_vol_{period}d'
                hl_range = (result['high'] - result['low']) / result['close']
                result[col_name] = hl_range.rolling(window=period).mean() * np.sqrt(252)

        # Vol of vol
        result = self.compute_vol_of_vol(result)

        # Drawdown
        result = self.compute_drawdown(result)

        self.logger.info(f"Computed {len(self.get_feature_columns(result))} features")

        return result

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature column names."""
        # Exclude OHLCV and date columns
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'trade_count', 'vwap']

        feature_cols = [col for col in df.columns if col not in exclude_cols]

        return feature_cols

    def create_target(
        self,
        df: pd.DataFrame,
        horizon_days: int = 5,
        drawdown_threshold: float = -0.025,
        vol_percentile: int = 60,
        vol_lookback_days: int = 252
    ) -> pd.DataFrame:
        """
        Create target labels for training.

        Target = 1 if either:
        - Max drawdown over next horizon_days <= drawdown_threshold
        - Next horizon_days realized vol > vol_percentile of past vol_lookback_days

        Args:
            df: DataFrame with price data
            horizon_days: Forward-looking horizon
            drawdown_threshold: Drawdown threshold (e.g., -0.025 = -2.5%)
            vol_percentile: Volatility percentile threshold
            vol_lookback_days: Lookback for vol distribution

        Returns:
            DataFrame with 'target' column
        """
        result = df.copy()

        # Forward-looking max drawdown
        # Calculate future max and min over next horizon_days
        future_dd = pd.Series(index=df.index, dtype=float)
        for i in range(len(df) - horizon_days):
            future_prices = df['close'].iloc[i+1:i+1+horizon_days]
            if len(future_prices) > 0:
                max_dd = ((future_prices.min() - df['close'].iloc[i]) / df['close'].iloc[i])
                future_dd.iloc[i] = max_dd

        # Forward-looking realized volatility
        log_returns = np.log(df['close'] / df['close'].shift(1))
        forward_vol = pd.Series(index=df.index, dtype=float)
        for i in range(len(df) - horizon_days):
            future_returns = log_returns.iloc[i+1:i+1+horizon_days]
            if len(future_returns) > 0:
                vol = future_returns.std() * np.sqrt(252)
                forward_vol.iloc[i] = vol

        # Historical vol distribution (rolling percentile)
        # Use historical vol (backward-looking) to set threshold
        historical_vol = log_returns.rolling(window=20).std() * np.sqrt(252)
        vol_threshold = historical_vol.rolling(window=vol_lookback_days, min_periods=60).quantile(vol_percentile / 100)

        # Create target
        drawdown_trigger = future_dd <= drawdown_threshold
        vol_trigger = forward_vol > vol_threshold

        result['target'] = (drawdown_trigger | vol_trigger).astype(int)

        # Also store components for analysis
        result['future_drawdown'] = future_dd
        result['future_vol'] = forward_vol
        result['vol_threshold'] = vol_threshold

        return result

    def prepare_training_data(
        self,
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
        dropna: bool = True
    ) -> tuple:
        """
        Prepare data for training.

        Args:
            df: DataFrame with features and target
            feature_columns: List of feature columns (if None, auto-detect)
            dropna: Drop rows with NaN values

        Returns:
            (X, y, feature_names)
        """
        if feature_columns is None:
            feature_columns = self.get_feature_columns(df)

        # Remove target-related columns from features
        feature_columns = [
            col for col in feature_columns
            if col not in ['target', 'future_drawdown', 'future_vol', 'vol_threshold']
        ]

        X = df[feature_columns].copy()
        y = df['target'].copy()

        self.logger.info(f"Initial data: {len(X)} samples")

        if dropna:
            # Log NaN statistics before dropping
            nan_counts = X.isna().sum()
            if nan_counts.any():
                self.logger.info(f"Features with NaN values:")
                for col, count in nan_counts[nan_counts > 0].items():
                    self.logger.info(f"  {col}: {count} NaN ({count/len(X)*100:.1f}%)")

            y_nan_count = y.isna().sum()
            if y_nan_count > 0:
                self.logger.info(f"Target has {y_nan_count} NaN values ({y_nan_count/len(y)*100:.1f}%)")

            # Drop rows with any NaN
            valid_mask = ~(X.isna().any(axis=1) | y.isna())
            rows_before = len(X)
            X = X[valid_mask]
            y = y[valid_mask]
            rows_dropped = rows_before - len(X)

            if rows_dropped > 0:
                self.logger.warning(
                    f"Dropped {rows_dropped} rows ({rows_dropped/rows_before*100:.1f}%) due to NaN values"
                )

        self.logger.info(f"Prepared training data: {len(X)} samples, {len(feature_columns)} features")
        self.logger.info(f"Target distribution: {y.value_counts().to_dict()}")

        if len(X) < 100:
            self.logger.warning(
                f"Only {len(X)} training samples available. "
                f"Recommend at least 500+ samples for reliable model training. "
                f"Consider using more historical data."
            )

        return X, y, feature_columns
