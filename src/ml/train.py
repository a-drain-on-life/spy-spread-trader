"""
ML model training with walk-forward validation.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
import json
import pickle

# Try LightGBM first, then XGBoost, then sklearn
try:
    import lightgbm as lgb
    ML_BACKEND = 'lightgbm'
except ImportError:
    try:
        import xgboost as xgb
        ML_BACKEND = 'xgboost'
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        ML_BACKEND = 'sklearn'

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from .features import FeatureEngine
from ..common.time_utils import market_calendar


class MLTrainer:
    """ML model trainer with walk-forward validation."""

    def __init__(
        self,
        feature_engine: FeatureEngine,
        ml_backend: Optional[str] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize ML trainer.

        Args:
            feature_engine: Feature engine instance
            ml_backend: Force specific backend ('lightgbm', 'xgboost', 'sklearn')
            logger: Logger instance
        """
        self.feature_engine = feature_engine
        self.ml_backend = ml_backend or ML_BACKEND
        self.logger = logger or logging.getLogger(__name__)

        self.logger.info(f"Using ML backend: {self.ml_backend}")

    def create_model(self, params: Optional[Dict] = None):
        """Create model instance based on backend."""
        if self.ml_backend == 'lightgbm':
            default_params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'random_state': 42,
            }
            if params:
                default_params.update(params)

            return lgb.LGBMClassifier(**default_params)

        elif self.ml_backend == 'xgboost':
            default_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 6,
                'learning_rate': 0.05,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
            }
            if params:
                default_params.update(params)

            return xgb.XGBClassifier(**default_params)

        else:  # sklearn
            default_params = {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'subsample': 0.8,
                'random_state': 42,
            }
            if params:
                default_params.update(params)

            return GradientBoostingClassifier(**default_params)

    def walk_forward_split(
        self,
        df: pd.DataFrame,
        initial_train_years: int = 3,
        validation_months: int = 6,
        roll_forward_months: int = 6
    ) -> List[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
        """
        Create walk-forward splits.

        Args:
            df: DataFrame with datetime index
            initial_train_years: Initial training window in years
            validation_months: Validation window in months
            roll_forward_months: How many months to roll forward each iteration

        Returns:
            List of (train_index, val_index) tuples
        """
        splits = []

        start_date = df.index.min()
        end_date = df.index.max()

        # Initial train end
        train_end = start_date + timedelta(days=initial_train_years * 365)

        while train_end < end_date:
            val_start = train_end
            val_end = val_start + timedelta(days=validation_months * 30)

            if val_end > end_date:
                val_end = end_date

            train_idx = df.index[df.index < train_end]
            val_idx = df.index[(df.index >= val_start) & (df.index < val_end)]

            if len(train_idx) > 0 and len(val_idx) > 0:
                splits.append((train_idx, val_idx))

            # Roll forward
            train_end = train_end + timedelta(days=roll_forward_months * 30)

        self.logger.info(f"Created {len(splits)} walk-forward splits")

        return splits

    def train_with_walk_forward(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        initial_train_years: int = 3,
        validation_months: int = 6,
        roll_forward_months: int = 6,
        model_params: Optional[Dict] = None,
        calibrate: bool = True
    ) -> Dict[str, Any]:
        """
        Train model with walk-forward validation.

        Args:
            X: Feature matrix
            y: Target labels
            initial_train_years: Initial training window
            validation_months: Validation window
            roll_forward_months: Roll-forward step
            model_params: Model hyperparameters
            calibrate: Apply probability calibration

        Returns:
            Dict with trained model, calibrator, and metrics
        """
        # Create walk-forward splits
        splits = self.walk_forward_split(
            X,
            initial_train_years,
            validation_months,
            roll_forward_months
        )

        # Store results
        fold_metrics = []
        fold_predictions = []

        # Handle case with insufficient data for walk-forward validation
        if len(splits) == 0:
            self.logger.warning(
                f"Insufficient data for walk-forward validation. "
                f"Only {len(X)} samples available. "
                f"Training single model without cross-validation."
            )
            # Train on 80% of data, validate on 20% for basic metrics
            split_idx = int(len(X) * 0.8)
            if split_idx < 10:  # Need at least 10 samples for train
                self.logger.error(
                    f"Only {len(X)} samples available. Need at least 50+ for reliable training."
                )
                # Train on all data anyway but warn user
                train_idx = X.index
                val_idx = X.index[-max(1, len(X) // 5):]  # Use last 20% for validation
            else:
                train_idx = X.index[:split_idx]
                val_idx = X.index[split_idx:]

            splits = [(train_idx, val_idx)]

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            self.logger.info(f"Training fold {fold_idx + 1}/{len(splits)}")

            X_train = X.loc[train_idx]
            y_train = y.loc[train_idx]
            X_val = X.loc[val_idx]
            y_val = y.loc[val_idx]

            # Check for class imbalance
            class_counts = y_train.value_counts()
            if len(class_counts) < 2:
                self.logger.warning(
                    f"Training fold has only one class: {class_counts.to_dict()}. "
                    f"Model may not train properly."
                )
            elif class_counts.min() / class_counts.max() < 0.1:
                self.logger.warning(
                    f"Severe class imbalance in training: {class_counts.to_dict()}. "
                    f"Consider collecting more data or adjusting target definition."
                )

            self.logger.info(
                f"  Train: {len(X_train)} samples ({train_idx.min().date()} to {train_idx.max().date()})"
            )
            self.logger.info(
                f"  Val: {len(X_val)} samples ({val_idx.min().date()} to {val_idx.max().date()})"
            )

            # Train model
            model = self.create_model(model_params)
            model.fit(X_train, y_train)

            # Predict
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = (y_pred_proba >= 0.5).astype(int)

            # Metrics
            metrics = self.compute_metrics(y_val, y_pred, y_pred_proba)
            fold_metrics.append(metrics)

            # Store predictions
            fold_predictions.append({
                'fold': fold_idx,
                'val_dates': val_idx,
                'y_true': y_val.values,
                'y_pred_proba': y_pred_proba,
                'y_pred': y_pred,
            })

            self.logger.info(f"  Metrics: {metrics}")

        # Train final model on all data
        self.logger.info("Training final model on all data...")
        final_model = self.create_model(model_params)
        final_model.fit(X, y)

        # Calibration
        calibrator = None
        if calibrate and len(fold_predictions) > 0:
            self.logger.info("Calibrating probabilities...")
            # Use all fold predictions for calibration
            all_y_true = np.concatenate([fp['y_true'] for fp in fold_predictions])
            all_y_proba = np.concatenate([fp['y_pred_proba'] for fp in fold_predictions])

            calibrator = self._calibrate_probabilities(all_y_proba.reshape(-1, 1), all_y_true)
        elif calibrate and len(fold_predictions) == 0:
            self.logger.warning("Skipping calibration - no validation folds available")

        # Aggregate metrics
        avg_metrics = self._aggregate_metrics(fold_metrics) if len(fold_metrics) > 0 else {}

        result = {
            'model': final_model,
            'calibrator': calibrator,
            'fold_metrics': fold_metrics,
            'avg_metrics': avg_metrics,
            'fold_predictions': fold_predictions,
            'n_folds': len(splits),
            'ml_backend': self.ml_backend,
        }

        return result

    def _calibrate_probabilities(self, y_proba: np.ndarray, y_true: np.ndarray):
        """Calibrate probabilities using isotonic regression."""
        from sklearn.isotonic import IsotonicRegression

        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(y_proba.ravel(), y_true)

        return calibrator

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc': roc_auc_score(y_true, y_pred_proba) if len(np.unique(y_true)) > 1 else 0.0,
        }

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negative'] = int(tn)
            metrics['false_positive'] = int(fp)
            metrics['false_negative'] = int(fn)
            metrics['true_positive'] = int(tp)

        return metrics

    def _aggregate_metrics(self, fold_metrics: List[Dict]) -> Dict[str, float]:
        """Aggregate metrics across folds."""
        metric_names = fold_metrics[0].keys()

        agg_metrics = {}
        for metric in metric_names:
            values = [fm[metric] for fm in fold_metrics if isinstance(fm[metric], (int, float))]
            if values:
                agg_metrics[f'{metric}_mean'] = np.mean(values)
                agg_metrics[f'{metric}_std'] = np.std(values)

        return agg_metrics

    def get_feature_importance(
        self,
        model,
        feature_names: List[str],
        top_n: int = 20
    ) -> pd.DataFrame:
        """Get feature importance."""
        if self.ml_backend == 'lightgbm':
            importance = model.feature_importances_
        elif self.ml_backend == 'xgboost':
            importance = model.feature_importances_
        else:  # sklearn
            importance = model.feature_importances_

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        return importance_df.head(top_n)

    def save_model(
        self,
        result: Dict[str, Any],
        feature_names: List[str],
        output_dir: str,
        run_id: Optional[str] = None
    ) -> str:
        """
        Save trained model and metadata.

        Args:
            result: Training result dict
            feature_names: List of feature names
            output_dir: Output directory
            run_id: Optional run ID (default: timestamp)

        Returns:
            Output directory path
        """
        if run_id is None:
            run_id = datetime.now().strftime('%Y%m%d_%H%M%S')

        output_path = Path(output_dir) / run_id
        output_path.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = output_path / 'model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(result['model'], f)
        self.logger.info(f"Saved model to {model_path}")

        # Save calibrator
        if result['calibrator'] is not None:
            calibrator_path = output_path / 'calibrator.pkl'
            with open(calibrator_path, 'wb') as f:
                pickle.dump(result['calibrator'], f)
            self.logger.info(f"Saved calibrator to {calibrator_path}")

        # Save feature names
        features_path = output_path / 'features.json'
        with open(features_path, 'w') as f:
            json.dump(feature_names, f, indent=2)
        self.logger.info(f"Saved features to {features_path}")

        # Save training report
        report = {
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'ml_backend': result['ml_backend'],
            'n_folds': result['n_folds'],
            'n_features': len(feature_names),
            'avg_metrics': result['avg_metrics'],
            'fold_metrics': result['fold_metrics'],
        }

        # Feature importance
        importance_df = self.get_feature_importance(result['model'], feature_names)
        report['feature_importance'] = importance_df.to_dict('records')

        report_path = output_path / 'training_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        self.logger.info(f"Saved training report to {report_path}")

        # Create symlink to latest
        latest_path = Path(output_dir) / 'latest'
        if latest_path.exists() or latest_path.is_symlink():
            latest_path.unlink()

        try:
            latest_path.symlink_to(run_id, target_is_directory=True)
        except (OSError, NotImplementedError):
            # Symlinks may not work on Windows without admin rights
            # Just skip creating the symlink
            self.logger.warning("Could not create symlink to latest model")

        return str(output_path)

    def load_model(self, model_path: str) -> Tuple[Any, Optional[Any], List[str]]:
        """
        Load trained model.

        Args:
            model_path: Path to model directory

        Returns:
            (model, calibrator, feature_names)
        """
        model_dir = Path(model_path)

        # Load model
        with open(model_dir / 'model.pkl', 'rb') as f:
            model = pickle.load(f)

        # Load calibrator
        calibrator = None
        calibrator_path = model_dir / 'calibrator.pkl'
        if calibrator_path.exists():
            with open(calibrator_path, 'rb') as f:
                calibrator = pickle.load(f)

        # Load features
        with open(model_dir / 'features.json', 'r') as f:
            feature_names = json.load(f)

        self.logger.info(f"Loaded model from {model_dir}")

        return model, calibrator, feature_names
