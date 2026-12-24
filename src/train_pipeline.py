
import re
import random
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd
import numpy as np
from unidecode import unidecode
from rapidfuzz import fuzz
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score

from src.normalization import normalize_name
from src.date_normalization import parse_date_options


ROOT = Path(__file__).resolve().parents[1]

A_PATH = ROOT / "data" / "register_a.csv"
B_PATH = ROOT / "data" / "register_b.csv"
SAMPLE_PATH = ROOT / "data" / "sample_key.csv"

OUTPUT = ROOT / "output"
MODEL_PATH = OUTPUT / "lightgbm_model.txt"

PREFIX_LENGTH = 5
MAX_FREQUENCY = 1000
NEGATIVES_PER_A = 30
SEED = 42
BATCH_SIZE = 25000

FEATURES = [
    "name_ratio", "name_token_sort", "name_token_set",
    "name_partial", "jurisdiction_match", "city_match",
    "address_ratio", "address_token_sort", "date_match",
    "year_match", "both_dates_present",
    "both_addresses_present", "both_cities_present"
]


def clean(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+", " ",
        unidecode(str(value)).lower().strip()
    )


def prefixes(name):
    return {
        word[:PREFIX_LENGTH]
        for word in normalize_name(name).split()
        if len(word) >= PREFIX_LENGTH
    }


def dates(value):
    return {
        d for d in parse_date_options(value)
        if d[1] is not None and d[2] is not None
    }


def make_features(a, b):
    na = normalize_name(a["name"])
    nb = normalize_name(b["name"])

    aa = clean(a["address_line"])
    ab = clean(b["address_line"])

    ca = clean(a["city"])
    cb = clean(b["city"])

    ja = clean(a["jurisdiction"])
    jb = clean(b["jurisdiction"])

    da = dates(a["incorporated"])
    db = dates(b["incorporated"])

    return {
        "name_ratio": fuzz.ratio(na, nb),
        "name_token_sort": fuzz.token_sort_ratio(na, nb),
        "name_token_set": fuzz.token_set_ratio(na, nb),
        "name_partial": fuzz.partial_ratio(na, nb),
        "jurisdiction_match": int(bool(ja) and ja == jb),
        "city_match": int(bool(ca) and ca == cb),
        "address_ratio": fuzz.ratio(aa, ab),
        "address_token_sort": fuzz.token_sort_ratio(aa, ab),
        "date_match": int(bool(da & db)),
        "year_match": int(
            bool({d[0] for d in da} & {d[0] for d in db})
        ),
        "both_dates_present": int(bool(da) and bool(db)),
        "both_addresses_present": int(bool(aa) and bool(ab)),
        "both_cities_present": int(bool(ca) and bool(cb))
    }


def build_candidates(df_a, df_b, selected_ids):
    prefix_index = defaultdict(list)
    frequency = Counter()
    date_index = defaultdict(list)

    for row in df_b.itertuples(index=False):
        b_id = str(row.record_id)

        for p in prefixes(row.name):
            prefix_index[p].append(b_id)
            frequency[p] += 1

        jurisdiction = clean(row.jurisdiction)

        if jurisdiction:
            for d in dates(row.incorporated):
                date_index[(d, jurisdiction)].append(b_id)

    result = defaultdict(set)

    for row in df_a.itertuples(index=False):
        a_id = str(row.record_id)

        if a_id not in selected_ids:
            continue

        jurisdiction = clean(row.jurisdiction)

        if jurisdiction:
            for d in dates(row.incorporated):
                result[a_id].update(
                    date_index.get((d, jurisdiction), [])
                )

        for p in prefixes(row.name):
            if frequency[p] <= MAX_FREQUENCY:
                result[a_id].update(prefix_index[p])

    return result


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    OUTPUT.mkdir(exist_ok=True)

    print("Loading datasets...")

    df_a = pd.read_csv(A_PATH).fillna("")
    df_b = pd.read_csv(B_PATH).fillna("")
    sample = pd.read_csv(SAMPLE_PATH)

    df_a["record_id"] = df_a["record_id"].astype(str)
    df_b["record_id"] = df_b["record_id"].astype(str)

    a_lookup = df_a.set_index("record_id").to_dict("index")
    b_lookup = df_b.set_index("record_id").to_dict("index")

    positive_by_a = defaultdict(set)

    for _, row in sample.iterrows():
        if pd.notna(row["b_record_id"]):
            positive_by_a[str(row["a_record_id"])].add(
                str(row["b_record_id"])
            )

    sample_ids = sorted(sample["a_record_id"].astype(str).unique())

    # Split A IDs BEFORE constructing training examples
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED
    )

    train_idx, val_idx = next(
        splitter.split(sample_ids, groups=sample_ids)
    )

    train_ids = {sample_ids[i] for i in train_idx}
    val_ids = {sample_ids[i] for i in val_idx}

    print("Training A records:", len(train_ids))
    print("Validation A records:", len(val_ids))

    print("\nGenerating training candidates...")
    train_candidates = build_candidates(df_a, df_b, train_ids)

    print("Generating validation candidates...")
    val_candidates = build_candidates(df_a, df_b, val_ids)

    # Build sampled training data
    X_train_rows = []
    y_train = []

    for a_id in sorted(train_ids):
        if a_id not in a_lookup:
            continue

        positives = positive_by_a.get(a_id, set())
        available = train_candidates.get(a_id, set()) - positives

        negatives = random.sample(
            sorted(available),
            min(NEGATIVES_PER_A, len(available))
        )

        for b_id, label in (
            [(b, 1) for b in positives] +
            [(b, 0) for b in negatives]
        ):
            if b_id in b_lookup:
                X_train_rows.append(
                    make_features(a_lookup[a_id], b_lookup[b_id])
                )
                y_train.append(label)

    X_train = pd.DataFrame(X_train_rows, columns=FEATURES)
    y_train = np.array(y_train)

    # Build FULL validation candidate set
    X_val_rows = []
    y_val = []

    total_val_true = 0
    retrieved_val_true = 0

    for a_id in sorted(val_ids):
        if a_id not in a_lookup:
            continue

        positives = positive_by_a.get(a_id, set())
        candidates = val_candidates.get(a_id, set())

        total_val_true += len(positives)
        retrieved_val_true += len(positives & candidates)

        for b_id in candidates:
            if b_id not in b_lookup:
                continue

            X_val_rows.append(
                make_features(a_lookup[a_id], b_lookup[b_id])
            )

            y_val.append(int(b_id in positives))

    X_val = pd.DataFrame(X_val_rows, columns=FEATURES)
    y_val = np.array(y_val)

    print("\nTraining examples:", len(X_train))
    print("Training positives:", int(y_train.sum()))
    print("Training negatives:", int(len(y_train) - y_train.sum()))

    print("\nFull validation candidates:", len(X_val))
    print("Validation positives found:", int(y_val.sum()))
    print("Validation true pairs:", total_val_true)

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training or validation dataset is empty.")

    print("\nTraining LightGBM...")

    model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=1,
        verbosity=-1
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    print("\n===== FULL-CANDIDATE VALIDATION =====")

    for threshold in [0.50, 0.70, 0.80, 0.90, 0.95, 0.99]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        print(
            f"Threshold={threshold:.2f} | "
            f"Precision={precision:.4f} | "
            f"Recall={recall:.4f} | "
            f"F1={f1:.4f} | "
            f"Predictions={int(predictions.sum()):,}"
        )

    blocking_recall = (
        retrieved_val_true / total_val_true
        if total_val_true else 0
    )

    print(f"\nValidation blocking recall: {blocking_recall:.2%}")

    model.booster_.save_model(str(MODEL_PATH))
    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
