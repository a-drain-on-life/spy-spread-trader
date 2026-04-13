"""
Configuration management with Pydantic validation.
"""
import os
import hashlib
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv


class AlpacaConfig(BaseModel):
    api_key: str = ""
    api_secret: str = ""
    base_url_paper: str
    base_url_live: str
    data_url: str


class PutSpreadConfig(BaseModel):
    short_delta_target: float
    short_delta_range: List[float]
    width_spy: float
    width_qqq: float
    width_iwm: float
    min_credit_multiplier: float


class IronCondorConfig(BaseModel):
    enabled: bool
    put_short_delta: float
    call_short_delta: float
    put_width: float
    call_width: float
    min_total_credit: float
    call_delta_breach: float
    put_delta_breach: float


class CondorConditionsConfig(BaseModel):
    max_realized_vol: float
    require_neutral_trend: bool


class ExitsConfig(BaseModel):
    profit_target_pct: float
    stop_loss_multiplier: float
    early_exit_multiplier: float
    time_exit_dte: int
    delta_breach_put: float
    delta_breach_call: float


class MonitoringConfig(BaseModel):
    check_interval_seconds: int
    eod_check_time: str


class StrategyConfig(BaseModel):
    primary_structure: str
    secondary_structure: str
    primary_underlying: str
    secondary_underlyings: List[str]
    entry_days: List[str]
    entry_time: str
    dte_range: List[int]
    put_spread: PutSpreadConfig
    iron_condor: IronCondorConfig
    condor_conditions: CondorConditionsConfig
    exits: ExitsConfig
    monitoring: MonitoringConfig


class KillSwitchConfig(BaseModel):
    max_drawdown_pct: float
    pause_days_on_drawdown: int
    max_daily_loss_pct: float
    pause_days_on_daily_loss: int
    max_api_errors: int
    api_error_window_minutes: int


class RiskConfig(BaseModel):
    base_risk_per_trade_pct: float
    max_total_open_risk_pct: float
    max_risk_per_underlying_pct: float
    max_concurrent_positions: int
    kill_switch: KillSwitchConfig


class MLRiskThresholdsConfig(BaseModel):
    high_risk_prob: float
    medium_risk_prob: float


class MLRiskMultipliersConfig(BaseModel):
    high_risk: float
    medium_risk: float
    low_risk: float


class MLTrainingConfig(BaseModel):
    lookback_years: int
    initial_train_years: int
    validation_months: int
    roll_forward_months: int


class MLFeaturesConfig(BaseModel):
    return_periods: List[int]
    realized_vol_periods: List[int]
    atr_period: int
    trend_smas: List[int]
    momentum_windows: List[int]
    intraday_vol_periods: List[int]
    vol_of_vol_window: int
    drawdown_periods: List[int]


class MLTargetConfig(BaseModel):
    horizon_days: int
    drawdown_threshold: float
    vol_percentile: int
    vol_lookback_days: int


class MLConfig(BaseModel):
    enabled: bool
    model_path: str
    calibrator_path: str
    features_path: str
    risk_thresholds: MLRiskThresholdsConfig
    risk_multipliers: MLRiskMultipliersConfig
    training: MLTrainingConfig
    features: MLFeaturesConfig
    target: MLTargetConfig


class FillModelConfig(BaseModel):
    credit_slippage_pct: float
    min_tick_slippage: int
    max_bid_ask_spread_pct: float
    fill_probability: float


class CostsConfig(BaseModel):
    commission_per_contract: float
    regulatory_fee_per_contract: float
    base_order_fee: float


class AssignmentConfig(BaseModel):
    enable_assignment_risk: bool
    assignment_dte_threshold: int
    assignment_itm_threshold: float
    assignment_extrinsic_threshold: float
    assignment_stock_slippage_pct: float


class MarginConfig(BaseModel):
    mode: str


class BacktestConfig(BaseModel):
    start_date: str
    end_date: str
    chain_mode: str
    chain_cache_path: str
    fill_model: FillModelConfig
    costs: CostsConfig
    assignment: AssignmentConfig
    margin: MarginConfig


class ScheduleConfig(BaseModel):
    premarket_prep_time: str
    ml_inference_time: str
    entry_check_time: str
    position_check_interval: int
    eod_check_time: str


class OrdersConfig(BaseModel):
    limit_order_timeout: int
    max_reprice_attempts: int
    reprice_tick_improvement: int
    retry_backoff_base: float
    max_retry_attempts: int


class SafetyConfig(BaseModel):
    enable_kill_switch: bool
    require_manual_resume: bool
    max_position_staleness_minutes: int


class LiveConfig(BaseModel):
    schedule: ScheduleConfig
    orders: OrdersConfig
    safety: SafetyConfig


class IVModelConfig(BaseModel):
    base_method: str
    base_vol_window: int
    base_vol_multiplier: float
    skew_enabled: bool
    skew_rate: float
    term_structure_enabled: bool
    term_structure_slope: float


class SyntheticConfig(BaseModel):
    risk_free_rate: float
    dividend_yield_spy: float
    dividend_yield_qqq: float
    dividend_yield_iwm: float
    iv_model: IVModelConfig


class DataConfig(BaseModel):
    bars_lookback_days: int
    intraday_bars_lookback_days: int
    intraday_timeframe: str
    cache_enabled: bool
    cache_dir: str
    cache_ttl_hours: int
    chain_snapshot_time: str
    chain_snapshot_expirations: int


class DatabaseConfig(BaseModel):
    path: str
    echo: bool
    pool_size: int


class LoggingComponentsConfig(BaseModel):
    alpaca_client: str
    backtest: str
    ml: str
    strategy: str
    execution: str


class LoggingConfig(BaseModel):
    level: str
    format: str
    log_dir: str
    max_file_size_mb: int
    backup_count: int
    components: LoggingComponentsConfig


class DashboardConfig(BaseModel):
    enabled: bool
    host: str
    port: int
    debug: bool


class AlertThresholdsConfig(BaseModel):
    position_loss_pct: float
    daily_loss_pct: float
    consecutive_losses: int


class AlertsConfig(BaseModel):
    enabled: bool
    channels: List[str]
    thresholds: AlertThresholdsConfig


class MetricsConfig(BaseModel):
    save_daily_snapshot: bool
    snapshot_time: str
    snapshot_dir: str


class MonitoringConfigFull(BaseModel):
    dashboard: DashboardConfig
    alerts: AlertsConfig
    metrics: MetricsConfig


class ArtifactsConfig(BaseModel):
    base_dir: str
    backtest_dir: str
    ml_dir: str
    reports_dir: str


class TradingConfig(BaseModel):
    mode: str
    initial_capital: float
    monthly_target: float


class Config(BaseModel):
    """Main configuration object."""
    trading: TradingConfig
    alpaca: AlpacaConfig
    strategy: StrategyConfig
    risk: RiskConfig
    ml: MLConfig
    backtest: BacktestConfig
    live: LiveConfig
    synthetic: SyntheticConfig
    data: DataConfig
    database: DatabaseConfig
    logging: LoggingConfig
    monitoring: MonitoringConfigFull
    artifacts: ArtifactsConfig
    timezone: str
    random_seed: int

    @field_validator('trading')
    @classmethod
    def validate_trading_mode(cls, v):
        if v.mode not in ['paper', 'live']:
            raise ValueError("trading.mode must be 'paper' or 'live'")
        return v


def load_config(config_path: str = "config.yaml") -> Config:
    """
    Load and validate configuration from YAML file.
    Loads credentials from .env file if present, or falls back to environment variables.
    """
    # Load .env file if it exists (searches current dir and parents)
    load_dotenv()

    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)

    # Override API credentials from environment variables (loaded from .env or shell)
    api_key = os.getenv('ALPACA_API_KEY')
    api_secret = os.getenv('ALPACA_API_SECRET')

    if api_key:
        config_dict['alpaca']['api_key'] = api_key
    if api_secret:
        config_dict['alpaca']['api_secret'] = api_secret

    # Optional overrides from .env
    if os.getenv('TRADING_MODE'):
        config_dict['trading']['mode'] = os.getenv('TRADING_MODE')
    if os.getenv('DATABASE_PATH'):
        config_dict['database']['path'] = os.getenv('DATABASE_PATH')
    if os.getenv('LOG_LEVEL'):
        config_dict['logging']['level'] = os.getenv('LOG_LEVEL')

    config = Config(**config_dict)
    return config


def get_config_hash(config: Config) -> str:
    """Generate hash of config for reproducibility tracking."""
    config_str = config.model_dump_json(exclude={'alpaca'})  # Exclude sensitive data
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


def ensure_directories(config: Config) -> None:
    """Ensure all required directories exist."""
    dirs_to_create = [
        config.logging.log_dir,
        config.data.cache_dir,
        config.backtest.chain_cache_path,
        config.artifacts.base_dir,
        config.artifacts.backtest_dir,
        config.artifacts.ml_dir,
        config.artifacts.reports_dir,
        config.monitoring.metrics.snapshot_dir,
    ]

    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
