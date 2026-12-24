# Entity Resolution & Record Reconciliation System

A Python-based entity resolution pipeline that identifies matching company records across two large datasets using data normalization, hybrid candidate generation, fuzzy matching, and LightGBM classification.

## Overview

The system reconciles company records from two datasets containing approximately 50,000 records each. It handles inconsistent company names, missing fields, abbreviations, formatting differences, and variations in incorporation dates.

## Key Features

- Company name normalization and legal suffix handling.
- Hybrid candidate generation using name prefixes and date-jurisdiction blocking.
- Fuzzy string matching with RapidFuzz.
- Feature-based classification using LightGBM.
- Optimized candidate filtering to reduce unnecessary comparisons.
- CSV-based input and output.
- Single-command execution through `run.sh`.

## Performance Results

| Metric | Result |
|---|---:|
| Labelled A records evaluated | 2,500 |
| Precision | 94.11% |
| Recall | 92.12% |
| F1 Score | 93.10% |
| Original candidate pairs | 10,943,559 |
| Candidates after filtering | 3,320,858 |
| Candidate reduction | 69.65% |
| Predicted matches | 30,980 |
| Full-dataset runtime | ~77 seconds |

*Evaluation metrics are measured against the labelled sample. Runtime was measured on a MacBook Air M2.*

## Tech Stack

- Python
- Pandas and NumPy
- LightGBM
- RapidFuzz
- Scikit-learn
- Data preprocessing and feature engineering

## Project Structure

```text
reconciler_problem_A/
├── data/
├── output/
│   └── lightgbm_model.txt
├── src/
│   ├── preprocessing.py
│   ├── normalization.py
│   ├── date_normalization.py
│   ├── candidate_generation.py
│   └── predict_optimized.py
├── claims.json
├── matches.csv
├── requirements.txt
├── run.sh
└── SETUP.md
```

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd reconciler_problem_A

python3 -m venv venv
source venv/bin/activate

python -m pip install -r requirements.txt
```

## Run

```bash
chmod +x run.sh

./run.sh data/register_a.csv data/register_b.csv matches.csv
```

The output file contains two columns without a header:

```text
A000001,B044517
A000003,B020583
```

## Evaluation

The system was evaluated using the provided labelled sample of 2,500 A records. Precision, recall, and F1 were calculated by comparing predicted record-ID pairs against the known mappings.

## Author

**Vaibhav Honnikere**  
Information Science Engineering  
[GitHub](https://github.com/Vaibhav7676-vrh)