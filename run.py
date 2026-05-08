"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Primetrade.ai - Task 0 Technical Assessment
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not valid YAML.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type validation
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(cfg['version'])}")

    logger.info(
        "Config loaded and validated | seed=%s | window=%s | version=%s",
        cfg["seed"], cfg["window"], cfg["version"],
    )
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading + validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (no rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    # Ensure 'close' is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_bad = df["close"].isna().sum()
    if n_bad > 0:
        logger.warning("%d non-numeric values in 'close' column; those rows will be dropped.", n_bad)
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid numeric rows remain in 'close' column after cleaning.")

    logger.info("Dataset loaded | rows=%d | columns=%s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean on 'close'.
    The first (window-1) rows will be NaN; those rows are excluded from
    signal computation (not filled), keeping the math honest.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    valid_count = rolling_mean.notna().sum()
    logger.info(
        "Rolling mean computed | window=%d | valid_rows=%d | nan_rows=%d",
        window, valid_count, window - 1,
    )
    return rolling_mean


def compute_signal(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal = NaN → dropped from rate).
    """
    signal = pd.Series(np.nan, index=df.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (df.loc[valid_mask, "close"] > rolling_mean[valid_mask]).astype(int)
    logger.info(
        "Signal generated | signal_1_count=%d | signal_0_count=%d | excluded_nan_rows=%d",
        int((signal == 1).sum()),
        int((signal == 0).sum()),
        int(signal.isna().sum()),
    )
    return signal


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.time()
    logger.info("=== Job started ===")
    logger.info(
        "Args | input=%s | config=%s | output=%s | log_file=%s",
        args.input, args.config, args.output, args.log_file,
    )

    version = "unknown"  # populated after config load

    try:
        # 1. Load + validate config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed, window = cfg["seed"], cfg["window"]

        # 2. Set random seed for reproducibility
        np.random.seed(seed)
        logger.info("Random seed set | seed=%d", seed)

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean
        logger.info("Computing rolling mean...")
        rolling_mean = compute_rolling_mean(df, window, logger)

        # 5. Signal
        logger.info("Generating binary signal...")
        signal = compute_signal(df, rolling_mean, logger)

        # 6. Metrics
        valid_signal = signal.dropna()
        rows_processed = len(valid_signal)
        signal_rate = float(valid_signal.mean())
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(
            "Metrics | rows_processed=%d | signal_rate=%.4f | latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics, logger)
        logger.info("=== Job completed successfully ===")
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.exception("Pipeline failed: %s", exc)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)

        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
