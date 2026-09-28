"""Generate deterministic PP, joint-condition, or SOP beams with a saved adapter."""
import argparse
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from condmsp.io import read_jsonl, write_jsonl
from condmsp.settings import BEAMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=BEAMS, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from condmsp.llm import BeamPredictor
    predictor = BeamPredictor(args.adapter)
    def predictions():
        for record in read_jsonl(args.input):
            yield {"id": record["id"], **predictor.predict(record["messages"], args.task)}
    write_jsonl(args.output, predictions())


if __name__ == "__main__":
    main()
