"""Build chat-format examples for PP, joint-condition prediction, or SOP."""
import argparse

from condmsp.conditions import Conditions
from condmsp.io import align, read_jsonl, write_jsonl
from condmsp.parsing import operation_sequence
from condmsp.prompts import (condition_response, joint_prompt, messages, pp_prompt,
                             precursor_types, sop_prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pp", "conditions", "sop"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predicted-conditions")
    parser.add_argument("--without-conditions", action="store_true")
    parser.add_argument("--inference", action="store_true", help="Do not append reference responses")
    args = parser.parse_args()
    records = read_jsonl(args.input)
    if args.task == "sop":
        if bool(args.predicted_conditions) == args.without_conditions:
            parser.error("SOP requires either --predicted-conditions or --without-conditions")
        conditions = read_jsonl(args.predicted_conditions) if args.predicted_conditions else None
        pairs = align(records, conditions) if conditions is not None else ((r, None) for r in records)
    else:
        if args.predicted_conditions or args.without_conditions:
            parser.error("Condition input options apply only to SOP")
        pairs = ((r, None) for r in records)
    output = []
    for record, prediction in pairs:
        target = record["target"]
        response = None
        if args.task == "pp":
            prompt = pp_prompt(target)
            if not args.inference:
                response = record["precursors"]
        elif args.task == "conditions":
            prompt = joint_prompt(target, record["precursors"])
            if not args.inference:
                response = condition_response(record["conditions"])
        else:
            if prediction is not None:
                if (prediction["target"] != target or prediction["precursors"] != record["precursors"]):
                    raise ValueError("Predicted conditions must match the exact target/precursor input")
                condition = Conditions(**prediction["predicted_conditions"])
            else:
                condition = None
            prompt = sop_prompt(target, record["precursors"], condition)
            if not args.inference:
                response = [[record["material_group"]], precursor_types(record["precursors"]),
                            record["precursors"], list(operation_sequence(record["operations"]))]
        output.append({"id": record["id"], "messages": messages(prompt, response)})
    write_jsonl(args.output, output)


if __name__ == "__main__":
    main()
