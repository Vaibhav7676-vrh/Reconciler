
import pandas as pd

SAMPLE = "data/sample_key.csv"
PREDICTIONS = "matches_optimized.csv"

sample = pd.read_csv(SAMPLE)

predictions = pd.read_csv(
    PREDICTIONS,
    header=None,
    names=["a_record_id", "b_record_id"],
    dtype=str
)

# Only evaluate A records for which ground truth exists
sample_ids = set(sample["a_record_id"].astype(str))

predictions["a_record_id"] = predictions["a_record_id"].astype(str)
predictions["b_record_id"] = predictions["b_record_id"].astype(str)

predictions = predictions[
    predictions["a_record_id"].isin(sample_ids)
]

true_pairs = set(
    zip(
        sample.loc[
            sample["b_record_id"].notna(), "a_record_id"
        ].astype(str),
        sample.loc[
            sample["b_record_id"].notna(), "b_record_id"
        ].astype(str)
    )
)

predicted_pairs = set(
    zip(
        predictions["a_record_id"],
        predictions["b_record_id"]
    )
)

correct = len(true_pairs & predicted_pairs)

precision = (
    correct / len(predicted_pairs)
    if predicted_pairs else 0
)

recall = correct / len(true_pairs) if true_pairs else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n===== LABELLED SAMPLE EVALUATION =====")
print("Labelled A records:", len(sample_ids))
print("Predicted pairs on labelled A:", len(predicted_pairs))
print("Known true pairs:", len(true_pairs))
print("Correct predictions:", correct)
print("False positives:", len(predicted_pairs) - correct)
print("Missed pairs:", len(true_pairs) - correct)
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1: {f1:.4f}")
