"""Reproduce the v7 competition submission from the supplied Avito CSV files."""

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
NONE = "NONE"
SEEDS = (451, 713, 1679, 2105, 9098)
REVIEW_WEIGHT = .65


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(directory, manifest):
    expected = manifest["data_sha256"]
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")
        if sha256(path) != digest:
            raise SystemExit(
                f"Input checksum mismatch: {path}. "
                "Use the unmodified competition CSV files to replay the release."
            )


def candidate_index(rows):
    from bid_price.candidates import candidate_spans, price_value

    records, bounds, groups = [], [0], []
    for i, row in enumerate(rows):
        for turn, message in enumerate(row["messages"]):
            if message["side"] is not False:
                continue
            text = message.get("text") or ""
            for start, stop in candidate_spans(text):
                value = text[start:stop]
                amount, scale = price_value(value, row["vertical"])
                records.append((value, turn, start, stop, amount * scale))
                groups.append(i)
        bounds.append(len(records))
    return {"records": records, "bounds": bounds, "groups": np.asarray(groups, dtype=int)}


def write_pickle(path, item):
    with path.open("wb") as stream:
        pickle.dump(item, stream, protocol=5)


def prepare_checkpoint(directory, work, manifest):
    from bid_price.candidates import read_split

    train, val, test = [read_split(directory, split) for split in ("train", "val", "test")]
    with np.load(ARTIFACTS / "scores" / "holdout_base.npz", allow_pickle=False) as scores:
        holdout = [train[int(i)] for i in scores["held"]]
        base, relation = scores["base"], scores["relation"]
    parts = {split: candidate_index(rows) for split, rows in (
        ("val", val), ("test", test), ("holdout", holdout)
    )}
    for split, part in parts.items():
        if len(part["records"]) != manifest["candidate_counts"][split]:
            raise RuntimeError(f"Candidate count does not match checkpoint on {split}")
    write_pickle(work / "advanced_features.pkl", (
        [[], val, test], [None, parts["val"], parts["test"]], None, None
    ))
    write_pickle(work / "semantic_holdout.pkl", (
        [[], holdout], [None, parts["holdout"]], None, base, relation
    ))
    for origin in (ARTIFACTS / "scores").glob("*.npz"):
        if origin.name != "holdout_base.npz":
            shutil.copyfile(origin, work / origin.name)
    return parts


def train_models(directory, work):
    import torch

    from bid_price import advanced, dialog_rank, holdout, model_scores, price_hard, price_rescue, relation

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    def stage(filename, operation, *args):
        if not (work / filename).is_file():
            print(f"Training {filename}", flush=True)
            operation(*args)

    stage("advanced_scores.npz", advanced.train, directory)
    stage("relation_scores.npz", relation.local_experiment)
    stage("refit_scores.npz", relation.refit, directory)
    if not (work / "meta_scores.npz").is_file():
        with (work / "advanced_features.pkl").open("rb") as stream:
            rows, part, features, _ = pickle.load(stream)
        model_scores.fit_cached_meta(rows, part, features)
    stage("semantic_holdout.pkl", holdout.prep_holdout, directory)
    stage("dialog_rank_scores.npz", dialog_rank.fit, "main")
    stage("dialog_rank_holdout.npz", dialog_rank.fit, "holdout")
    stage("price_rescue_main.npz", price_rescue.train, "main")
    stage("price_rescue_holdout.npz", price_rescue.train, "holdout")
    stage("price_hard_main.npz", price_hard.train, "main")
    stage("price_hard_holdout.npz", price_hard.train, "holdout")
    with (work / "advanced_features.pkl").open("rb") as stream:
        parts = pickle.load(stream)[1]
    with (work / "semantic_holdout.pkl").open("rb") as stream:
        control = pickle.load(stream)[1][1]
    return {"val": parts[1], "test": parts[2], "holdout": control}


def unpack_judgments(work, parts):
    """Restore candidate names from the local data, using only numeric votes."""
    judgments = read_json(ARTIFACTS / "llm_votes.json")

    def write_jsonl(path, entries):
        with path.open("w", encoding="utf-8") as file:
            for entry in entries:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    for split, votes in judgments.items():
        part = parts[split]

        def decode(row, index):
            if index == -2:
                return None
            if index == -1:
                return NONE
            lower, upper = part["bounds"][row:row+2]
            if not 0 <= index < upper - lower:
                raise ValueError(f"Invalid candidate offset for {split}, row {row}")
            return part["records"][lower + index][0]

        write_jsonl(work / f"judged_cuda_numeric_{split}.jsonl", (
            {"index": row, "selection": decode(row, index), "margin": margin}
            for row, index, margin in votes["gate"]
        ))
        write_jsonl(work / f"learned_judge_{split}_multi.jsonl", (
            {"index": row, "winner": decode(row, winner),
             "log": {decode(row, index): score for index, score in estimates},
             "votes": [decode(row, index) for index in shown]}
            for row, winner, estimates, shown in votes["multi"]
        ))
        write_jsonl(work / f"learned_judge_{split}_binary.jsonl", (
            {"index": row, "proof": {decode(row, index): score for index, score in estimates}}
            for row, estimates in votes["binary"]
        ))


def refresh_judgments():
    from bid_price import judge, learned_judge

    for split in ("val", "test"):
        judge.query(split)
    for split in ("val", "holdout", "test"):
        learned_judge.query_multi(split)
        learned_judge.query_binary(split)


def patch_price(row, offset):
    if offset is None:
        return NONE
    turn, left, right = offset
    message = row["messages"][turn]
    text = message.get("text") or ""
    if message["side"] is not False or not 0 <= left < right <= len(text):
        raise ValueError("Manual correction points outside a buyer message")
    return text[left:right]


def predict(samples):
    from bid_price import judge, learned_meta, stacking

    review = learned_meta.features("test")
    rows, automatic, features, *_ = review
    probability = np.mean([
        stacking.grouped_fit(samples, 1., seed=seed, evaluation=features, fold_predict=True)
        for seed in SEEDS
    ], axis=0)
    meta = learned_meta.decide(review, probability, REVIEW_WEIGHT, "full")
    base_rows, candidates = judge.load("test")
    if [r["chat_id"] for r in rows] != [r["chat_id"] for r in base_rows]:
        raise RuntimeError("Test candidate order mismatch")
    gate = judge.load_judged("test")
    patches = read_json(ARTIFACTS / "manual_spans.json")

    output = []
    for i, row in enumerate(rows):
        key = str(i)
        answer = judge.policy(candidates[i], judge.THRESHOLDS[row["vertical"]],
                              gate.get(i), 1.35, "removes")
        if key in patches["services"]:
            answer = patch_price(row, patches["services"][key])
        elif row["vertical"] != "Services" and meta[i] != automatic[i]:
            answer = meta[i]
        if key in patches["final"]:
            answer = patch_price(row, patches["final"][key])
        if not answer or answer != answer.strip():
            raise ValueError(f"Invalid answer at test row {i}")
        if answer != NONE and not any(
            answer in (m.get("text") or "") for m in row["messages"] if m["side"] is False
        ):
            raise ValueError(f"Answer is not a buyer fragment at test row {i}")
        output.append((row["chat_id"], answer))
    return output


def evaluate(samples, path):
    from bid_price import judge, learned_meta, stacking

    estimates = [stacking.grouped_fit(samples, 1., seed=seed) for seed in SEEDS]
    for i, dataset in enumerate(samples):
        rows, base, *_ = dataset
        estimate = np.mean([result[i] for result in estimates], axis=0)
        fixed = learned_meta.decide(dataset, estimate, REVIEW_WEIGHT, "full")
        result = np.where(np.array([r["vertical"] == "Services" for r in rows]), base, fixed)
        start = judge.macro(rows, base)[0]
        end, details = judge.macro(rows, result)
        split = ("val", "holdout")[i]
        print(f"{split} ({len(rows)} dialogues) macro-F1 {start:.6f} -> {end:.6f}")
        print("  " + ", ".join(f"{name} {float(value[0]):.6f}" for name, value in details.items()))
        if path is not None and split == "val":
            write_csv(path, list(zip((row["chat_id"] for row in rows), result)))


def write_csv(path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(pairs)
    try:
        with temp.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader) != ["chat_id", "target_price"] or list(map(tuple, reader)) != pairs:
                raise RuntimeError("CSV round-trip verification failed")
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with the three task CSV files")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--work-dir", type=Path, default=Path(".avito-work"))
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--val-output", type=Path, help="write the cross-fitted validation predictions")
    parser.add_argument("--retrain", action="store_true", help="retrain the supervised prediction stages")
    parser.add_argument("--refresh-llm", action="store_true",
                        help="rerun verifier requests against a local llama-server on port 11564")
    args = parser.parse_args()
    directory = args.data_dir.resolve()
    manifest = read_json(ARTIFACTS / "manifest.json")
    check_inputs(directory, manifest)
    mode = "retrained" if args.retrain else "release"
    if args.refresh_llm:
        mode += "-fresh-verifier"
    work = (args.work_dir / mode).resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.environ["AVITO_WORK_DIR"] = str(work)
    if args.retrain:
        parts = train_models(directory, work)
    else:
        parts = prepare_checkpoint(directory, work, manifest)
    if args.refresh_llm:
        refresh_judgments()
    else:
        unpack_judgments(work, parts)

    from bid_price import learned_meta

    samples = [learned_meta.features(split) for split in ("val", "holdout")]
    pairs = predict(samples)
    if len(pairs) != manifest["answer_rows"] or len({key for key, _ in pairs}) != len(pairs):
        raise RuntimeError("The output must include exactly one answer per test chat")
    output = args.output.resolve()
    write_csv(output, pairs)
    matches = sha256(output) == manifest["release_sha256"]
    if not (args.retrain or args.refresh_llm) and not matches:
        raise RuntimeError("The output does not match the v7 release checksum")
    print(f"Wrote {len(pairs)} predictions to {output}")
    print(f"Matches submitted v7 SHA-256: {'yes' if matches else 'no'}")
    if args.evaluate or args.val_output:
        evaluate(samples, args.val_output.resolve() if args.val_output else None)


if __name__ == "__main__":
    main()
