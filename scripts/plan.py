"""Construct predicted-precursor routes and select them under resource budgets."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from condmsp.io import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Target records with PP outputs and per-precursor predictions")
    parser.add_argument("--database", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--temperature-tolerance", type=float, default=0)
    args = parser.parse_args()
    limits = {name: getattr(args, name) for name in ("trials", "runs", "hours")}
    if all(value is None for value in limits.values()):
        parser.error("Specify at least one resource budget")
    from condmsp.fusion import RankFusion
    from condmsp.pipeline import build_routes
    from condmsp.planning import plan
    from condmsp.retrieval import ProcedureIndex

    index = ProcedureIndex(read_jsonl(args.database))
    fusion = RankFusion(**json.loads(Path(args.calibration).read_text()))
    def plans():
        for record in read_jsonl(args.input):
            routes = build_routes(record["target"], record["pp_predictions"], record["pp_logprobs"],
                                  record["branches"], index, fusion)
            result = plan(routes, method="milp", limits=limits, halfwidth=args.temperature_tolerance)
            yield {"id": record["id"], "target": record["target"], **result}
    write_jsonl(args.output, plans())


if __name__ == "__main__":
    main()
