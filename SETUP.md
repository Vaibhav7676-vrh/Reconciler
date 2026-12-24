
# Problem A - The Reconciler

## Requirements

- Python 3.9 or later
- pip

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Input files

The solution requires:

- register_a.csv
- register_b.csv

Both files must contain the expected reconciliation columns.

## Model

The trained LightGBM model must be available at:

```text
output/lightgbm_model.txt
```

## Execution

Make the script executable:

```bash
chmod +x run.sh
```

Run the reconciliation:

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

Arguments:

1. Input Register A CSV
2. Input Register B CSV
3. Output matches CSV

## Output format

The output file contains two columns:

```text
a_record_id,b_record_id
```

The actual output has no header.

Each row represents a predicted A-to-B record match.

## Execution constraints

The runner limits common numerical-library thread settings to one thread.

The solution performs reconciliation locally without requiring internet access during execution.
