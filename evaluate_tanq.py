import argparse
import json
import os
import sys

# Make local imports work when running inside this folder.
# This avoids: ModuleNotFoundError: No module named 'tanq'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tanq_utils  # local file

def load_jsonl(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions_path",
        required=True,
        help="JSONL file that contains predictions and TANQ fields (e.g., outputs/xxx.jsonl)",
    )
    ap.add_argument(
        "--prediction_key",
        default="prediction_table",
        help="Key in predictions JSON objects that stores the predicted table",
    )
    ap.add_argument(
        "--gold_path",
        default="data/v1/test.jsonl",
        help="Gold TANQ JSONL (default: data/v1/test.jsonl). Used only to sanity check init_qids.",
    )
    args = ap.parse_args()

    preds = load_jsonl(args.predictions_path)

    # Evaluate: expects each entry to have:
    #   - init_qid
    #   - ext_question_rephrased
    #   - answer_table (gold)
    # and prediction under args.prediction_key
    score, samples = tanq_utils.evaluate_tables(
        preds,
        table_key=args.prediction_key,
        gold_table_key="answer_table",
    )

    print(json.dumps(score, indent=2))

    # Optional: dump per-sample metrics for inspection
    out_samples = args.predictions_path + ".per_sample.json"
    with open(out_samples, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print("wrote per-sample:", out_samples)

if __name__ == "__main__":
    main()
