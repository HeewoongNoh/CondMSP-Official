"""Fit condition experts or combine frozen experts with joint-LLM predictions."""
import argparse
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from condmsp.io import align, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--train", required=True)
    fit.add_argument("--output", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--input", required=True)
    predict.add_argument("--joint-predictions", required=True)
    predict.add_argument("--experts", required=True)
    predict.add_argument("--output", required=True)
    args = parser.parse_args()

    import joblib
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from condmsp.conditions import combine, parse_joint
    from condmsp.experts import ConditionExperts
    from condmsp.prompts import joint_prompt, messages

    with threadpool_limits(limits=1):
        if args.command == "fit":
            path = Path(args.output)
            if path.exists():
                raise FileExistsError(path)
            experts = ConditionExperts().fit(read_jsonl(args.train))
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(experts, path)
        else:
            inputs = read_jsonl(args.input)
            joint_predictions = read_jsonl(args.joint_predictions)
            aligned = list(align(inputs, joint_predictions))
            experts = joblib.load(args.experts)
            expert_predictions = experts.predict(inputs)
            output = []
            for (record, joint), expert in zip(aligned, expert_predictions):
                expected = messages(joint_prompt(record["target"], record["precursors"]))
                if joint["messages"] != expected:
                    raise ValueError("Joint predictions do not match the target/precursor prompt")
                top = joint["predictions"][0]
                condition = combine(parse_joint(top) if top is not None else {}, expert)
                output.append({"id": record["id"], "target": record["target"],
                               "precursors": record["precursors"], "predicted_conditions": condition.to_dict()})
            write_jsonl(args.output, output)


if __name__ == "__main__":
    main()
