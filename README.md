# MLOps Rolling Mean Signal Pipeline

A minimal MLOps-style batch job that computes a binary trading signal from OHLCV data using a rolling mean on `close` prices.

---

## Project Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md
```

---

## Local Run Instructions

**Prerequisites:** Python 3.9+

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the pipeline:
   ```bash
   python run.py \
     --input data.csv \
     --config config.yaml \
     --output metrics.json \
     --log-file run.log
   ```

3. Check outputs:
   ```bash
   cat metrics.json
   cat run.log
   ```

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

The container prints `metrics.json` to stdout on completion.  
Exit code `0` = success, non-zero = failure.

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size              |
| `version` | string | Pipeline version tag                  |

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 22,
  "seed": 42,
  "status": "success"
}
```

> **Note on `rows_processed`:** The first `window - 1` rows (4 rows for `window=5`) are excluded from signal computation because their rolling mean is undefined (NaN). This is intentional and consistent — not filled or back-filled — to keep the math honest.

---

## Signal Logic

```
rolling_mean[i] = mean(close[i-window+1 : i+1])   # requires full window
signal[i]       = 1 if close[i] > rolling_mean[i] else 0
```

Rows where `rolling_mean` is NaN are excluded from both `rows_processed` and `signal_rate`.

---

## Error Handling

The pipeline handles and reports these error conditions cleanly:

- Missing input file
- Unreadable / malformed CSV
- Empty CSV
- Missing `close` column
- Non-numeric values in `close` column
- Missing or invalid config keys

On any error, `metrics.json` is still written with `"status": "error"` and an `"error_message"` field.
