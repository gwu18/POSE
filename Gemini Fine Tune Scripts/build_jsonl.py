#!/usr/bin/env python3
"""Prepare multimodal posture-coaching SFT data using simulated classifier scores.

Sanitized adaptation of the original build_jsonl.py. No model is loaded.
Requires an explicit bucket, object prefix, reference directory, participant
splits, and a new output directory. Never deletes existing files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

FOURLABEL = ("forward_head", "slouched", "transient")
FAULT_THRESHOLD = 0.60

REPLIES = {
    "good": "Your posture looks steady. Keep your feet flat and your shoulders relaxed.",
    "forward_head": "Your chin is forward. Tuck your chin and lengthen the back of your neck.",
    "slouched": "Your back is rounded. Sit back into the chair and lift your chest.",
    "forward_head+slouched": (
        "Your chin is forward and your back is rounded. "
        "Tuck your chin and sit back into the chair."
    ),
    "transient": "I'll pause feedback while you move. Sit still when you're ready.",
    "unsure": "I'm not sure about this frame. Sit tall and check that the screen is at eye level.",
}


def project_scenario(label: str) -> str | None:
    parts = [p for p in label.split("+") if p]
    if "transient" in parts:
        return "transient"
    faults = [f for f in FOURLABEL if f in parts and f != "transient"]
    # preserve canonical order
    faults = [f for f in ("forward_head", "slouched") if f in faults]
    if faults:
        return "+".join(faults)
    if label == "good":
        return "good"
    # perched_edge / rounded_shoulders only — not produced by fourlabelModel.pt
    return None


def scores_for(scenario: str, confidence: float) -> dict[str, float]:
    low = random.uniform(0.05, 0.22)
    high = confidence
    mid = random.uniform(0.35, 0.55)
    if scenario == "good":
        return {
            "forward_head": random.uniform(0.04, 0.18),
            "slouched": random.uniform(0.04, 0.18),
            "transient": random.uniform(0.02, 0.12),
        }
    if scenario == "forward_head":
        return {"forward_head": high, "slouched": low, "transient": low}
    if scenario == "slouched":
        return {"forward_head": low, "slouched": high, "transient": low}
    if scenario == "forward_head+slouched":
        return {
            "forward_head": high,
            "slouched": max(0.70, confidence - 0.05),
            "transient": low,
        }
    if scenario == "transient":
        return {
            "forward_head": mid if random.random() < 0.5 else low,
            "slouched": mid if random.random() < 0.5 else low,
            "transient": high,
        }
    if scenario == "unsure":
        return {
            "forward_head": random.uniform(0.40, 0.55),
            "slouched": random.uniform(0.35, 0.55),
            "transient": random.uniform(0.10, 0.30),
        }
    raise ValueError(scenario)


def active_faults(scores: dict[str, float]) -> str:
    if scores["transient"] >= FAULT_THRESHOLD:
        return "transient"
    faults = [n for n in ("forward_head", "slouched") if scores[n] >= FAULT_THRESHOLD]
    return "+".join(faults) if faults else "none (good posture)"


def prompt_text(scores: dict[str, float]) -> str:
    score_line = (
        f"forward_head={scores['forward_head']:.2f}, "
        f"slouched={scores['slouched']:.2f}, "
        f"transient={scores['transient']:.2f}"
    )
    return (
        "Model A (fourlabel TCN) outputs: "
        f"{score_line}. "
        f"Active faults: {active_faults(scores)}. "
        "Reply with one short spoken correction for the user."
    )


def example(gcs_name: str, scenario: str, confidence: float, image_uri: str) -> dict:
    scores = scores_for(scenario, confidence)
    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "fileData": {
                            "mimeType": "image/jpeg",
                            "fileUri": f"{image_uri}/{gcs_name}",
                        }
                    },
                    {"text": prompt_text(scores)},
                ],
            },
            {"role": "model", "parts": [{"text": REPLIES[scenario]}]},
        ],
        "generationConfig": {"mediaResolution": "MEDIA_RESOLUTION_LOW"},
    }


def load_rows(reference: Path, participants: set[str]) -> list[dict]:
    if not reference.is_dir():
        raise ValueError("Reference directory does not exist")
    rows = []
    metadata_files = sorted(reference.glob("*/metadata.jsonl"))
    if not metadata_files:
        raise ValueError("No session metadata.jsonl files found")
    for meta in metadata_files:
        if not meta.resolve().is_relative_to(reference):
            raise ValueError("Metadata must stay inside the reference directory")
        with meta.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                pid = row["pid"]
                if pid not in participants:
                    raise ValueError(f"Unassigned participant in {meta.name}:{line_number}")
                scenario = project_scenario(row["label"])
                if scenario is None:
                    continue
                image = Path(row["image"])
                if image.is_absolute():
                    raise ValueError("Image paths must be relative to the reference directory")
                src = (reference / image).resolve()
                if not src.is_relative_to(reference):
                    raise ValueError("Image paths must stay inside the reference directory")
                if not src.is_file() or src.suffix.lower() not in (".jpg", ".jpeg"):
                    raise ValueError("Missing JPEG image referenced by metadata")
                rows.append({
                    "pid": pid,
                    "session": row["session"],
                    "scenario": scenario,
                    "src": src,
                    "timestamp_s": row["timestamp_s"],
                    "raw_label": row["label"],
                })
    return rows

def take_balanced(items: list[dict], per_scenario: int) -> list[dict]:
    by = {}
    for row in items:
        by.setdefault(row["scenario"], []).append(row)
    chosen = []
    for scenario, group in by.items():
        random.shuffle(group)
        chosen.extend(group[:per_scenario])
    # Add a small unsure set by reusing borderline projections from good/fault frames
    pool = [r for r in items if r["scenario"] in ("good", "forward_head", "slouched")]
    random.shuffle(pool)
    for row in pool[: max(10, per_scenario // 3)]:
        u = dict(row)
        u["scenario"] = "unsure"
        chosen.append(u)
    random.shuffle(chosen)
    return chosen


def materialize(rows: list[dict], split: str, output: Path, image_uri: str) -> list[dict]:
    out_rows = []
    for i, row in enumerate(rows):
        scenario = row["scenario"]
        confidence = random.uniform(0.40, 0.55) if scenario == "unsure" else random.uniform(0.78, 0.96)
        # Avoid participant IDs, session names, and source filenames in cloud object names.
        name = f"{split}_{i:06d}.jpg"
        shutil.copyfile(row["src"], output / name)
        out_rows.append(example(name, scenario, confidence, image_uri))
    return out_rows


def load_splits(path: Path) -> dict[str, list[str]]:
    splits = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Splits must contain exactly train, val, and test")
    seen = set()
    for name, members in splits.items():
        if not isinstance(members, list) or not members:
            raise ValueError(f"{name} must contain at least one participant ID")
        for member in members:
            if not isinstance(member, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", member):
                raise ValueError("Participant IDs must use letters, numbers, underscores, or hyphens")
            if member in seen:
                raise ValueError("A participant must appear in exactly one split")
            seen.add(member)
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True, help="Your private Cloud Storage bucket name, without gs://")
    parser.add_argument("--gcs-prefix", required=True, help="New cloud object prefix for this run")
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="Must not already exist")
    parser.add_argument("--max-train-per-scenario", type=int, default=80)
    parser.add_argument("--max-val-per-scenario", type=int, default=25)
    parser.add_argument("--seed", type=int, default=663)
    args = parser.parse_args()
    try:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]", args.bucket):
            raise ValueError("Supply a bucket name, not a URL")
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", args.gcs_prefix) or any(
            part in ("", ".", "..") for part in args.gcs_prefix.split("/")
        ):
            raise ValueError("Use a relative object prefix with safe, nonempty segments")
        if min(args.max_train_per_scenario, args.max_val_per_scenario) < 1:
            raise ValueError("Scenario limits must be positive")
        reference = args.reference_dir.resolve()
        output = args.output_dir.resolve()
        if output.exists():
            raise ValueError("Output directory already exists; choose a new directory")
        if output.is_relative_to(reference):
            raise ValueError("Output must be outside the reference directory")
        splits = load_splits(args.splits)
        participants = {pid for members in splits.values() for pid in members}
        rows = load_rows(reference, participants)
        pools = {name: [r for r in rows if r["pid"] in members] for name, members in splits.items()}
        if any(not pool for pool in pools.values()):
            raise ValueError("Each split must contain usable labeled images")
        random.seed(args.seed)
        train = take_balanced(pools["train"], args.max_train_per_scenario)
        val = take_balanced(pools["val"], args.max_val_per_scenario)
        output.mkdir(parents=True, exist_ok=False)
        images = output / "images"
        images.mkdir()
        image_uri = f"gs://{args.bucket}/{args.gcs_prefix}/images"
        counts = {}
        for name, selected in (("train", train), ("val", val)):
            records = materialize(selected, name, images, image_uri)
            (output / f"sft_{name}.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            counts[name] = dict(Counter(row["scenario"] for row in selected))
        # Held-out source paths stay relative and local; the launcher never uploads this index.
        heldout = [
            {**{key: row[key] for key in ("pid", "session", "scenario", "raw_label", "timestamp_s")},
             "image": row["src"].relative_to(reference).as_posix()}
            for row in pools["test"]
        ]
        (output / "heldout_test.json").write_text(json.dumps(heldout, indent=2) + "\n", encoding="utf-8")
        summary = {"seed": args.seed, "scores": "simulated, not model predictions",
                   "examples_by_scenario": counts, "heldout_images": len(heldout)}
        (output / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Prepared private data in {output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
