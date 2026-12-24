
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

A_PATH = ROOT / "data" / "register_a.csv"
B_PATH = ROOT / "data" / "register_b.csv"

MODEL_PATH = ROOT / "output" / "lightgbm_model.txt"
OUTPUT_PATH = ROOT / "matches.csv"

PREFIX_LENGTH = 5
MAX_PREFIX_FREQUENCY = 1000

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


def get_prefixes(normalized_name):
    return {
        word[:PREFIX_LENGTH]
        for word in normalized_name.split()
        if len(word) >= PREFIX_LENGTH
    }


def get_dates(value):
    return frozenset(
        d for d in parse_date_options(value)
        if d[1] is not None and d[2] is not None
    )


def prepare_record(row):
    """Normalize and parse each record only once."""

    name = normalize_name(row["name"])
    address = clean(row["address_line"])
    city = clean(row["city"])
    jurisdiction = clean(row["jurisdiction"])

    date_values = get_dates(row["incorporated"])
    years = frozenset(d[0] for d in date_values)

    return {
        "id": str(row["record_id"]),
        "name": name,
        "prefixes": get_prefixes(name),
        "address": address,
        "city": city,
        "jurisdiction": jurisdiction,
        "dates": date_values,
        "years": years,
    }


def build_indexes(prepared_b):
    print("Building candidate indexes...")

    prefix_index = defaultdict(list)
    prefix_frequency = Counter()
    date_index = defaultdict(list)

    for record in prepared_b:
        b_id = record["id"]

        for prefix in record["prefixes"]:
            prefix_index[prefix].append(b_id)
            prefix_frequency[prefix] += 1

        jurisdiction = record["jurisdiction"]

        if jurisdiction:
            for date in record["dates"]:
                date_index[(date, jurisdiction)].append(b_id)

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

    jurisdiction = record["jurisdiction"]

    # Date + jurisdiction blocking
    if jurisdiction:
        for date in record["dates"]:
            candidates.update(
                date_index.get((date, jurisdiction), [])
            )

    # Rare-prefix blocking
    for prefix in record["prefixes"]:
        if prefix_frequency[prefix] <= MAX_PREFIX_FREQUENCY:
            candidates.update(prefix_index[prefix])

    return candidates


def score_batch(
    model,
    writer,
    a_indices,
    b_indices,
    a_records,
    b_lookup,
    batch_pairs
):
    if not batch_pairs:
        return 0

    # Fetch precomputed values instead of recalculating them
    a_names = [a_records[i]["name"] for i in a_indices]
    b_names = [b_lookup[bid]["name"] for bid in batch_pairs]

    a_addresses = [a_records[i]["address"] for i in a_indices]
    b_addresses = [b_lookup[bid]["address"] for bid in batch_pairs]

    # RapidFuzz pairwise calculations in optimized C++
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

    both_dates = []
    both_addresses = []
    both_cities = []

    for a_idx, b_id in zip(a_indices, batch_pairs):
        a = a_records[a_idx]
        b = b_lookup[b_id]

        jurisdiction_match.append(
            int(bool(a["jurisdiction"]) and
                a["jurisdiction"] == b["jurisdiction"])
        )

        city_match.append(
            int(bool(a["city"]) and a["city"] == b["city"])
        )

        date_match.append(
            int(bool(a["dates"] & b["dates"]))
        )

        year_match.append(
            int(bool(a["years"] & b["years"]))
        )

        both_dates.append(
            int(bool(a["dates"]) and bool(b["dates"]))
        )

        both_addresses.append(
            int(bool(a["address"]) and bool(b["address"]))
        )

        both_cities.append(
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
        "both_dates_present": both_dates,
        "both_addresses_present": both_addresses,
        "both_cities_present": both_cities,
    }, columns=FEATURE_COLUMNS)

    probabilities = model.predict(X)

    matches = 0

    for (a_id, b_id), probability in zip(
        zip(
            [a_records[i]["id"] for i in a_indices],
            batch_pairs
        ),
        probabilities
    ):
        if probability >= THRESHOLD:
            writer.writerow([a_id, b_id])
            matches += 1

    return matches


def main():
    print("Loading datasets...")

    df_a = pd.read_csv(A_PATH).fillna("")
    df_b = pd.read_csv(B_PATH).fillna("")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("Loading LightGBM model...")
    model = lgb.Booster(model_file=str(MODEL_PATH))

    print("Precomputing A records...")
    a_records = [
        prepare_record(row)
        for row in df_a.to_dict("records")
    ]

    print("Precomputing B records...")
    prepared_b = [
        prepare_record(row)
        for row in df_b.to_dict("records")
    ]

    # Preserve the original behavior for duplicate B IDs:
    # the last row for an ID is used during feature calculation.
    b_lookup = {
        record["id"]: record
        for record in prepared_b
    }

    prefix_index, prefix_frequency, date_index = build_indexes(
        prepared_b
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_candidates = 0
    total_matches = 0

    batch_a_indices = []
    batch_b_ids = []

    print("\nGenerating and scoring candidates...")

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)

        for position, a_record in enumerate(a_records):
            candidates = generate_candidates(
                a_record,
                prefix_index,
                prefix_frequency,
                date_index
            )

            total_candidates += len(candidates)

            for b_id in candidates:
                if b_id not in b_lookup:
                    continue

                batch_a_indices.append(position)
                batch_b_ids.append(b_id)

                if len(batch_b_ids) >= BATCH_SIZE:
                    total_matches += score_batch(
                        model,
                        writer,
                        batch_a_indices,
                        batch_b_ids,
                        a_records,
                        b_lookup,
                        batch_b_ids
                    )

                    batch_a_indices.clear()
                    batch_b_ids.clear()

            if (position + 1) % 5000 == 0:
                print(
                    f"Processed {position + 1:,} A records | "
                    f"Candidates: {total_candidates:,} | "
                    f"Matches: {total_matches:,}"
                )

        if batch_b_ids:
            total_matches += score_batch(
                model,
                writer,
                batch_a_indices,
                batch_b_ids,
                a_records,
                b_lookup,
                batch_b_ids
            )

    print("\n===== OPTIMIZED INFERENCE COMPLETE =====")
    print("Total candidate pairs:", f"{total_candidates:,}")
    print("Predicted matches:", f"{total_matches:,}")
    print("Threshold:", THRESHOLD)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
