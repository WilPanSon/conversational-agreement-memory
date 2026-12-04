#!/usr/bin/env python3
"""Score dialogue pilot predictions, counting missing/invalid answers as wrong.

Use: python score_predictions.py predictions_256.jsonl
All score denominators are the full expected set, never submitted rows only.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

STATUSES = {"ACCEPTED", "REJECTED", "PENDING", "SUPERSEDED"}


def norm(value):
    return str(value).strip().strip('`"\' ').rstrip('.').casefold()


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(answer_key, dataset, submissions):
    expected = {(r["id"], r["question_type"]): r for r in answer_key}
    candidates = {r["id"]: {norm(e) for e in r["entities"]} for r in dataset}
    allowed_status = {norm(x) for x in STATUSES}
    by_method = defaultdict(dict)
    for r in submissions:
        key = (r["id"], r["question_type"])
        if key not in expected:
            raise ValueError(f"Unknown prediction: {key}")
        method = r.get("method", "default")
        if key in by_method[method]:
            raise ValueError(f"Duplicate prediction for {method}: {key}")
        by_method[method][key] = r.get("prediction")

    reports = {}
    for method, answers in sorted(by_method.items()):
        scores = defaultdict(lambda: {"correct":0,"expected":0,"submitted":0,"invalid":0})
        false_agreement = unresolved_count = valid_unresolved = 0
        for key, gold in expected.items():
            record, question = key
            present = key in answers
            prediction = norm(answers[key]) if present else ""
            valid_options = (allowed_status if question == "grounding_status" else
                             candidates[record] | ({"unresolved"} if question == "reference_resolution" else set()))
            valid = present and prediction in valid_options
            correct = valid and prediction == norm(gold["answer"])
            for scope in ("all", f"condition:{gold['condition']}"):
                sc = scores[question, scope]
                sc["correct"] += int(correct)
                sc["expected"] += 1
                sc["submitted"] += int(present)
                sc["invalid"] += int(present and not valid)
            if question == "reference_resolution" and norm(gold["answer"]) == "unresolved":
                unresolved_count += 1
                valid_unresolved += int(valid)
                false_agreement += int(valid and prediction != "unresolved")
        reports[method] = {"scores":{f"{q} / {scope}":{**v,
                                  "accuracy":v["correct"]/v["expected"]} for (q,scope),v in sorted(scores.items())},
                           "coverage":f"{len(answers)}/{len(expected)}",
                           "false_agreement_all":false_agreement/unresolved_count if unresolved_count else None,
                           "false_agreement_valid":false_agreement/valid_unresolved if valid_unresolved else None,
                           "unresolved_total":unresolved_count,"unresolved_valid":valid_unresolved}
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--answers",type=Path,default=Path(__file__).resolve().parent / "answer_key.jsonl")
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent / "pilot_development.jsonl")
    args = parser.parse_args()
    reports = evaluate(load_jsonl(args.answers),load_jsonl(args.data),load_jsonl(args.predictions))
    for method, report in reports.items():
        print(f"\nMETHOD: {method} | coverage: {report['coverage']}")
        for label,score in report["scores"].items():
            print(f"{label}: {score['correct']}/{score['expected']} = {score['accuracy']:.3f}"
                  f" | submitted {score['submitted']} | invalid {score['invalid']}")
        print(f"False agreement (all unresolved cases): {report['false_agreement_all']:.3f}"
              f" | valid-only: {report['false_agreement_valid']:.3f}"
              if report["false_agreement_valid"] is not None else "False agreement: n/a")


if __name__ == "__main__":
    main()
