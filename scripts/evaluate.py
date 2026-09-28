"""Evaluate operation exact match or recipe recovery on explicitly supplied rows."""
import argparse
import json
from pathlib import Path

from condmsp.evaluation import operation_exact_at_k, recipe_recovery
from condmsp.io import align, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("sop", "planning"), required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--indices", help="Optional JSON list (or {'keep': [...]}) of zero-based evaluation indices")
    args = parser.parse_args()
    references, predictions = read_jsonl(args.references), read_jsonl(args.predictions)
    pairs = list(align(references, predictions))
    indices = list(range(len(pairs)))
    if args.indices:
        indices = json.loads(Path(args.indices).read_text())
        if isinstance(indices, dict):
            indices = indices["keep"]
        if (len(indices) != len(set(indices)) or
                any(not isinstance(i, int) or i < 0 or i >= len(pairs) for i in indices)):
            raise ValueError("Invalid evaluation indices")
    if not indices:
        raise ValueError("No evaluation rows")
    result = {"n": len(indices)}
    if args.task == "sop":
        for k in (1, 3, 5, 10, 20, 30):
            hits = [operation_exact_at_k(predictions[i].get("predictions", predictions[i].get("operations", [])),
                                         references[i]["operations"], k) for i in indices]
            result[f"exact@{k}"] = sum(hits) / len(hits)
    else:
        hits = [recipe_recovery(predictions[i]["selected"], references[i].get("references", [references[i]]))
                for i in indices]
        result["recipe_recovery"] = sum(hits) / len(hits)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
