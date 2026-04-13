"""
Structured logging utilities with JSON support.
"""
import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional
from pythonjsonlogger import jsonlogger


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional fields."""

    def add_fields(self, log_record: Dict, record: logging.LogRecord, message_dict: Dict):
        super().add_fields(log_record, record, message_dict)

        # Add timestamp in ISO format
        log_record['timestamp'] = datetime.utcnow().isoformat() + 'Z'

        # Add component/module
        log_record['component'] = record.name

        # Add log level
        log_record['level'] = record.levelname

        # Add filename and line number
        log_record['location'] = f"{record.filename}:{record.lineno}"


class TextFormatter(logging.Formatter):
    """Custom text formatter for console output."""

    def format(self, record: logging.LogRecord) -> str:
        # Format: [2024-01-01 10:00:00] [INFO] [component] Message
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        return f"[{timestamp}] [{record.levelname}] [{record.name}] {record.getMessage()}"


def setup_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_dir: str = "./logs/",
    component: str = "main",
    max_file_size_mb: int = 100,
    backup_count: int = 10
) -> logging.Logger:
    """
    Setup logging with both file and console handlers.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_format: Format type ("json" or "text")
        log_dir: Directory for log files
        component: Component/module name
        max_file_size_mb: Max size of each log file before rotation
        backup_count: Number of backup log files to keep

    Returns:
        Logger instance
    """
    # Create logger
    logger = logging.getLogger(component)
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Create log directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # File handler (always JSON for machine parsing)
    log_file = Path(log_dir) / f"{component}.jsonl"
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_file_size_mb * 1024 * 1024,
        backupCount=backup_count
    )
    file_handler.setLevel(logging.DEBUG)  # Capture all levels to file
    file_handler.setFormatter(CustomJsonFormatter())
    logger.addHandler(file_handler)

    # Console handler (use requested format)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))

    if log_format == "json":
        console_handler.setFormatter(CustomJsonFormatter())
    else:
        console_handler.setFormatter(TextFormatter())

    logger.addHandler(console_handler)

    # Prevent propagation to root logger
    logger.propagate = False

    return logger


def log_event(
    logger: logging.Logger,
    level: str,
    code: str,
    message: str,
    **kwargs: Any
) -> None:
    """
    Log a structured event with additional context.

    Args:
        logger: Logger instance
        level: Log level (debug, info, warning, error, critical)
        code: Event code (e.g., "TRADE_OPENED", "ORDER_FILLED")
        message: Human-readable message
        **kwargs: Additional key-value pairs to include in log
    """
    log_data = {
        'code': code,
        'message': message,
        **kwargs
    }

    log_method = getattr(logger, level.lower())
    log_method(json.dumps(log_data) if isinstance(log_data, dict) else message, extra=log_data)


def log_trade(
    logger: logging.Logger,
    action: str,
    symbol: str,
    structure: str,
    **kwargs: Any
) -> None:
    """Log a trade event."""
    log_event(
        logger,
        level='info',
        code=f"TRADE_{action.upper()}",
        message=f"{action} {structure} on {symbol}",
        action=action,
        symbol=symbol,
        structure=structure,
        **kwargs
    )


def log_order(
    logger: logging.Logger,
    action: str,
    order_id: str,
    **kwargs: Any
) -> None:
    """Log an order event."""
    log_event(
        logger,
        level='info',
        code=f"ORDER_{action.upper()}",
        message=f"Order {action}: {order_id}",
        action=action,
        order_id=order_id,
        **kwargs
    )


def log_error(
    logger: logging.Logger,
    error_type: str,
    message: str,
    exception: Optional[Exception] = None,
    **kwargs: Any
) -> None:
    """Log an error event."""
    log_data = {
        'error_type': error_type,
        **kwargs
    }

    if exception:
        log_data['exception'] = str(exception)
        log_data['exception_type'] = type(exception).__name__

    log_event(
        logger,
        level='error',
        code=f"ERROR_{error_type.upper()}",
        message=message,
        **log_data
    )


def log_metric(
    logger: logging.Logger,
    metric_name: str,
    value: float,
    **kwargs: Any
) -> None:
    """Log a metric value."""
    log_event(
        logger,
        level='info',
        code='METRIC',
        message=f"{metric_name}: {value}",
        metric=metric_name,
        value=value,
        **kwargs
    )


# Import rotating file handler
import logging.handlers
