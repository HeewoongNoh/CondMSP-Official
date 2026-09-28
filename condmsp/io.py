"""JSON interfaces shared by the command-line tools."""
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Record IDs must be unique")
    return records


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def align(records, predictions):
    """Require the same IDs and row order before combining predictions."""
    if [r["id"] for r in records] != [r["id"] for r in predictions]:
        raise ValueError("Prediction IDs or row order do not match the inputs")
    return zip(records, predictions)
