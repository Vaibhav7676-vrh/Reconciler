
import re
from collections import defaultdict, Counter
from pathlib import Path

import pandas as pd
from unidecode import unidecode

from src.normalization import normalize_name
from src.date_normalization import parse_date_options


# Project paths
ROOT = Path(__file__).resolve().parents[1]

A_PATH = ROOT / "data" / "register_a.csv"
B_PATH = ROOT / "data" / "register_b.csv"
SAMPLE_PATH = ROOT / "data" / "sample_key.csv"

OUTPUT_PATH = ROOT / "output" / "candidates.csv"

# Blocking configuration
MAX_PREFIX_FREQUENCY = 1000
PREFIX_LENGTH = 5


def normalize_field(value):
    if pd.isna(value):
        return ""

    value = unidecode(str(value)).lower().strip()
    value = re.sub(r"\s+", " ", value)

    return value


def normalize_registry(value):
    if pd.isna(value):
        return ""

    return "".join(re.findall(r"\d", str(value)))


def get_name_prefixes(name):
    core_name = normalize_name(name)

    return {
        word[:PREFIX_LENGTH]
        for word in core_name.split()
        if len(word) >= PREFIX_LENGTH
    }


def get_full_dates(value):
    options = parse_date_options(value)

    return {
        date for date in options
        if date[1] is not None and date[2] is not None
    }


def generate_candidates(df_a, df_b):

    date_index = defaultdict(list)
    registry_index = defaultdict(list)
    prefix_index = defaultdict(list)

    prefix_frequency = Counter()

    # Build indexes from Register B
    for row in df_b.itertuples(index=False):

        jurisdiction = normalize_field(row.jurisdiction)

        if jurisdiction:
            for date in get_full_dates(row.incorporated):
                date_index[(date, jurisdiction)].append(
                    str(row.record_id)
                )

        registry = normalize_registry(row.registry_ref)

        if registry:
            registry_index[registry].append(
                str(row.record_id)
            )

        for prefix in get_name_prefixes(row.name):
            prefix_frequency[prefix] += 1

    # Select prefixes based on frequency
    rare_prefixes = {
        prefix
        for prefix, count in prefix_frequency.items()
        if count <= MAX_PREFIX_FREQUENCY
    }

    # Build prefix index
    for row in df_b.itertuples(index=False):

        b_id = str(row.record_id)

        for prefix in get_name_prefixes(row.name):
            if prefix in rare_prefixes:
                prefix_index[prefix].append(b_id)

    print("Indexes built:")
    print("Date + jurisdiction keys:", len(date_index))
    print("Registry reference keys:", len(registry_index))
    print("Name prefixes:", len(prefix_index))

    # Generate candidate pairs
    candidates = set()

    route_counts = Counter()

    for row in df_a.itertuples(index=False):

        a_id = str(row.record_id)

        # Route 1: Date + jurisdiction
        jurisdiction = normalize_field(row.jurisdiction)

        if jurisdiction:
            for date in get_full_dates(row.incorporated):

                key = (date, jurisdiction)

                for b_id in date_index.get(key, []):

                    pair = (a_id, b_id)

                    if pair not in candidates:
                        route_counts["date_jurisdiction"] += 1

                    candidates.add(pair)

        # Route 2: Adaptive rare name prefixes
        for prefix in get_name_prefixes(row.name):

            if prefix not in rare_prefixes:
                continue

            for b_id in prefix_index.get(prefix, []):

                pair = (a_id, b_id)

                if pair not in candidates:
                    route_counts["name_prefix"] += 1

                candidates.add(pair)

        # Route 3: Exact registry reference
        registry = normalize_registry(row.registry_ref)

        if registry:
            for b_id in registry_index.get(registry, []):

                pair = (a_id, b_id)

                if pair not in candidates:
                    route_counts["registry"] += 1

                candidates.add(pair)

    return candidates, route_counts


def evaluate_candidates(candidates):

    sample = pd.read_csv(SAMPLE_PATH)

    matched = sample.dropna(subset=["b_record_id"])

    true_pairs = set(
        zip(
            matched["a_record_id"].astype(str),
            matched["b_record_id"].astype(str)
        )
    )

    found = true_pairs.intersection(candidates)

    recall = len(found) / len(true_pairs) if true_pairs else 0

    print("\n===== Candidate Evaluation =====")
    print("True matched pairs:", len(true_pairs))
    print("True pairs retrieved:", len(found))
    print("True pairs missed:", len(true_pairs) - len(found))
    print(f"Candidate recall: {recall:.2%}")


def main():

    print("Loading datasets...")

    df_a = pd.read_csv(A_PATH)
    df_b = pd.read_csv(B_PATH)

    print("Register A:", len(df_a))
    print("Register B:", len(df_b))

    candidates, route_counts = generate_candidates(df_a, df_b)

    print("\n===== Candidate Generation Results =====")
    print("Total unique candidates:", len(candidates))

    for route, count in route_counts.items():
        print(f"{route}: {count}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(
        sorted(candidates),
        columns=["a_record_id", "b_record_id"]
    )

    result.to_csv(OUTPUT_PATH, index=False)

    print("\nCandidates saved to:", OUTPUT_PATH)

    evaluate_candidates(candidates)


if __name__ == "__main__":
    main()
