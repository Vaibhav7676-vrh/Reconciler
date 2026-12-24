
import argparse
import csv
import re
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import lightgbm as lgb

from unidecode import unidecode
from rapidfuzz import fuzz, process

from src.normalization import normalize_name
from src.date_normalization import parse_date_options


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "output" / "lightgbm_model.txt"

PREFIX_LENGTH = 5
MAX_PREFIX_FREQUENCY = 1000

NAME_THRESHOLD = 60
THRESHOLD = 0.99
BATCH_SIZE = 25_000


FEATURE_COLUMNS = [
    "name_ratio",
    "name_token_sort",
    "name_token_set",
    "name_partial",
    "jurisdiction_match",
    "city_match",
    "address_ratio",
    "address_token_sort",
    "date_match",
    "year_match",
    "both_dates_present",
    "both_addresses_present",
    "both_cities_present",
]


def clean(value):
    if pd.isna(value):
        return ""

    return re.sub(
        r"\s+",
        " ",
        unidecode(str(value)).lower().strip()
    )


def get_dates(value):
    return frozenset(
        d for d in parse_date_options(value)
        if d[1] is not None and d[2] is not None
    )


def prepare_record(row):
    name = normalize_name(row["name"])
    address = clean(row["address_line"])
    city = clean(row["city"])
    jurisdiction = clean(row["jurisdiction"])

    date_values = get_dates(row["incorporated"])

    return {
        "id": str(row["record_id"]),
        "name": name,
        "prefixes": {
            word[:PREFIX_LENGTH]
            for word in name.split()
            if len(word) >= PREFIX_LENGTH
        },
        "address": address,
        "city": city,
        "jurisdiction": jurisdiction,
        "dates": date_values,
        "years": frozenset(d[0] for d in date_values),
    }


def build_indexes(records):
    print("Building candidate indexes...")

    prefix_index = defaultdict(list)
    prefix_frequency = Counter()
    date_index = defaultdict(list)

    for record in records:
        record_id = record["id"]

        for prefix in record["prefixes"]:
            prefix_index[prefix].append(record_id)
            prefix_frequency[prefix] += 1

        if record["jurisdiction"]:
            for date in record["dates"]:
                date_index[
                    (date, record["jurisdiction"])
                ].append(record_id)

    print("Prefix indexes:", len(prefix_index))
    print("Date indexes:", len(date_index))

    return prefix_index, prefix_frequency, date_index


def generate_candidates(
    record,
    prefix_index,
    prefix_frequency,
    date_index
):
    candidates = set()

    # Date + jurisdiction blocking
    if record["jurisdiction"]:
        for date in record["dates"]:
            candidates.update(
                date_index.get(
                    (date, record["jurisdiction"]), []
                )
            )

    # Rare name-prefix blocking
    for prefix in record["prefixes"]:
        if prefix_frequency[prefix] <= MAX_PREFIX_FREQUENCY:
            candidates.update(prefix_index[prefix])

    return candidates


def passes_hybrid_filter(a, b):
    # Condition 1: company-name similarity
    name_similarity = fuzz.ratio(a["name"], b["name"])

    if name_similarity >= NAME_THRESHOLD:
        return True

    # Condition 2: same jurisdiction and common incorporation date
    date_jurisdiction_match = (
        bool(a["jurisdiction"])
        and a["jurisdiction"] == b["jurisdiction"]
        and bool(a["dates"] & b["dates"])
    )

    if date_jurisdiction_match:
        return True

    # Condition 3: exact normalized address
    exact_address_match = (
        bool(a["address"])
        and a["address"] == b["address"]
    )

    if exact_address_match:
        return True

    # Condition 4: same city and jurisdiction
    city_jurisdiction_match = (
        bool(a["city"])
        and a["city"] == b["city"]
        and bool(a["jurisdiction"])
        and a["jurisdiction"] == b["jurisdiction"]
    )

    return city_jurisdiction_match


def score_batch(model, writer, batch, a_records, b_lookup):
    if not batch:
        return 0

    a_names = [
        a_records[a_idx]["name"]
        for a_idx, _ in batch
    ]

    b_names = [
        b_lookup[b_id]["name"]
        for _, b_id in batch
    ]

    a_addresses = [
        a_records[a_idx]["address"]
        for a_idx, _ in batch
    ]

    b_addresses = [
        b_lookup[b_id]["address"]
        for _, b_id in batch
    ]

    # Pairwise fuzzy similarities using RapidFuzz
    name_ratio = process.cpdist(
        a_names, b_names,
        scorer=fuzz.ratio,
        workers=1,
        dtype=np.float32
    )

    name_token_sort = process.cpdist(
        a_names, b_names,
        scorer=fuzz.token_sort_ratio,
        workers=1,
        dtype=np.float32
    )

    name_token_set = process.cpdist(
        a_names, b_names,
        scorer=fuzz.token_set_ratio,
        workers=1,
        dtype=np.float32
    )

    name_partial = process.cpdist(
        a_names, b_names,
        scorer=fuzz.partial_ratio,
        workers=1,
        dtype=np.float32
    )

    address_ratio = process.cpdist(
        a_addresses, b_addresses,
        scorer=fuzz.ratio,
        workers=1,
        dtype=np.float32
    )

    address_token_sort = process.cpdist(
        a_addresses, b_addresses,
        scorer=fuzz.token_sort_ratio,
        workers=1,
        dtype=np.float32
    )

    jurisdiction_match = []
    city_match = []
    date_match = []
    year_match = []

    both_dates_present = []
    both_addresses_present = []
    both_cities_present = []

    for a_idx, b_id in batch:
        a = a_records[a_idx]
        b = b_lookup[b_id]

        jurisdiction_match.append(
            int(
                bool(a["jurisdiction"])
                and a["jurisdiction"] == b["jurisdiction"]
            )
        )

        city_match.append(
            int(
                bool(a["city"])
                and a["city"] == b["city"]
            )
        )

        date_match.append(
            int(bool(a["dates"] & b["dates"]))
        )

        year_match.append(
            int(bool(a["years"] & b["years"]))
        )

        both_dates_present.append(
            int(bool(a["dates"]) and bool(b["dates"]))
        )

        both_addresses_present.append(
            int(bool(a["address"]) and bool(b["address"]))
        )

        both_cities_present.append(
            int(bool(a["city"]) and bool(b["city"]))
        )

    X = pd.DataFrame({
        "name_ratio": name_ratio,
        "name_token_sort": name_token_sort,
        "name_token_set": name_token_set,
        "name_partial": name_partial,
        "jurisdiction_match": jurisdiction_match,
        "city_match": city_match,
        "address_ratio": address_ratio,
        "address_token_sort": address_token_sort,
        "date_match": date_match,
        "year_match": year_match,
        "both_dates_present": both_dates_present,
        "both_addresses_present": both_addresses_present,
        "both_cities_present": both_cities_present,
    }, columns=FEATURE_COLUMNS)

    probabilities = model.predict(X)

    matches = 0

    for (a_idx, b_id), probability in zip(batch, probabilities):
        if probability >= THRESHOLD:
            writer.writerow([
                a_records[a_idx]["id"],
                b_id
            ])
            matches += 1

    return matches


def main():
    parser = argparse.ArgumentParser(
        description="Company record reconciliation"
    )

    parser.add_argument("input_a")
    parser.add_argument("input_b")
    parser.add_argument("output")

    args = parser.parse_args()

    input_a = Path(args.input_a).resolve()
    input_b = Path(args.input_b).resolve()
    output_path = Path(args.output).resolve()

    if not input_a.is_file():
        raise FileNotFoundError(f"Input A not found: {input_a}")

    if not input_b.is_file():
        raise FileNotFoundError(f"Input B not found: {input_b}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("Loading datasets...")

    df_a = pd.read_csv(input_a).fillna("")
    df_b = pd.read_csv(input_b).fillna("")

    print("Loading LightGBM model...")
    model = lgb.Booster(model_file=str(MODEL_PATH))

    print("Precomputing A records...")
    a_records = [
        prepare_record(row)
        for row in df_a.to_dict("records")
    ]

    print("Precomputing B records...")
    b_records = [
        prepare_record(row)
        for row in df_b.to_dict("records")
    ]

    # Preserve existing behavior for duplicate B record IDs.
    b_lookup = {
        record["id"]: record
        for record in b_records
    }

    prefix_index, prefix_frequency, date_index = build_indexes(
        b_records
    )

    total_candidates = 0
    total_filtered = 0
    total_matches = 0

    batch = []

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\nGenerating, filtering and scoring candidates...")

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        for position, a in enumerate(a_records):
            candidates = generate_candidates(
                a,
                prefix_index,
                prefix_frequency,
                date_index
            )

            total_candidates += len(candidates)

            for b_id in candidates:
                b = b_lookup.get(b_id)

                if b is None:
                    continue

                if not passes_hybrid_filter(a, b):
                    continue

                total_filtered += 1
                batch.append((position, b_id))

                if len(batch) >= BATCH_SIZE:
                    total_matches += score_batch(
                        model,
                        writer,
                        batch,
                        a_records,
                        b_lookup
                    )

                    batch.clear()

            if (position + 1) % 5000 == 0:
                print(
                    f"Processed {position + 1:,} A records | "
                    f"Original candidates: {total_candidates:,} | "
                    f"Surviving filter: {total_filtered:,} | "
                    f"Matches: {total_matches:,}"
                )

        if batch:
            total_matches += score_batch(
                model,
                writer,
                batch,
                a_records,
                b_lookup
            )

    reduction = (
        1 - total_filtered / total_candidates
        if total_candidates else 0
    )

    print("\n===== OPTIMIZED INFERENCE COMPLETE =====")
    print("Original candidates:", f"{total_candidates:,}")
    print("Candidates after hybrid filter:", f"{total_filtered:,}")
    print("Candidate reduction:", f"{reduction:.2%}")
    print("Predicted matches:", f"{total_matches:,}")
    print("Threshold:", THRESHOLD)
    print("Output:", output_path)


if __name__ == "__main__":
    main()
