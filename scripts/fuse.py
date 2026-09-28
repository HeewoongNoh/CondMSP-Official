"""Fit rank calibration on validation queries or fuse saved SOP candidates."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from condmsp.io import align, read_jsonl, write_jsonl
from condmsp.parsing import operation_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--input", required=True, help="Records with precursors and predicted_conditions")
        command.add_argument("--database", required=True, help="Training procedures with predicted_conditions")
        command.add_argument("--llm", required=True, help="SOP beam predictions")
        command.add_argument("--output", required=True)
        if name == "predict":
            command.add_argument("--calibration", required=True)
    args = parser.parse_args()
    from condmsp.conditions import Conditions
    from condmsp.fusion import RankFusion
    from condmsp.prompts import messages, sop_prompt
    from condmsp.retrieval import ProcedureIndex

    records = read_jsonl(args.input)
    beam_rows = read_jsonl(args.llm)
    index = ProcedureIndex(read_jsonl(args.database))
    generated, retrieved = [], []
    for record, beams in align(records, beam_rows):
        condition = Conditions(**record["predicted_conditions"])
        expected = messages(sop_prompt(record["target"], record["precursors"], condition))
        if beams["messages"] != expected:
            raise ValueError("SOP predictions must match this target/precursor/condition prompt")
        candidates = []
        for response in beams["predictions"]:
            try:
                candidates.append(operation_sequence(response))
            except (ValueError, SyntaxError, AttributeError, TypeError):
                continue
        generated.append(candidates)
        retrieved.append(index.retrieve(record["precursors"], condition))
    if args.command == "fit":
        calibration = RankFusion.fit(generated, retrieved, [operation_sequence(r["operations"]) for r in records])
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(asdict(calibration), stream, indent=2)
    else:
        calibration = RankFusion(**json.loads(Path(args.calibration).read_text()))
        write_jsonl(args.output, [{"id": r["id"], "operations": calibration.fuse(g, t)}
                                  for r, g, t in zip(records, generated, retrieved)])


if __name__ == "__main__":
    main()
