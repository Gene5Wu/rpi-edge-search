"""Rebuild both COCO panels and compare CPU inference with all twelve archived mAP50 values."""

import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_holdout import fetch_image

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
MODELS = ROOT / "models/measured"
HASHES = {
    "yolov5n": "8ffc2ac1e11edcfed7aa5c7321b1eba6c0ef21ac706663a74f983678b1d7688e",
    "yolov5s": "9bffdefd262dc106f027b2774374285aee67f2b8bfe08694f2f348d4af53a26c",
}


def prepare(panel, local_images):
    """Validate the published split and obtain its original JPEGs from COCO or a local copy."""
    folder = ROOT / "data" / panel
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BENCH / f"{panel}_manifest.json").read_bytes())
    raw = gzip.decompress((BENCH / f"{panel}_annotations.json.gz").read_bytes())
    subset = json.loads(raw)
    ids = sorted(im["id"] for im in subset["images"])
    if ids != sorted(manifest["image_ids"]) or len(subset["annotations"]) != manifest["num_annotations"]:
        raise ValueError(f"{panel}: annotations disagree with the published manifest")
    (folder / "annotations.json").write_bytes(raw)

    def get(meta):
        """Download one missing image and verify its dimensions."""
        fetch_image(meta, images / meta["file_name"], local_images)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, _ in enumerate(pool.map(get, subset["images"]), 1):
            if count % 25 == 0:
                print(f"{panel}: {count}/{len(ids)} images ready", flush=True)
    return folder


def evaluate(panel, folder, expected):
    """Run the original evaluator and verify complete coverage and rounded mAP50."""
    output = ROOT / "results" / "accuracy" / panel
    subprocess.run([
        sys.executable, str(ROOT / "scripts/evaluate_accuracy.py"), "--data", str(folder),
        "--models-dir", str(MODELS), "--models", *HASHES, "--resolutions", "320", "416", "640",
        "--precision", "fp32", "--conf", "0.001", "--iou", "0.65", "--out", str(output),
    ], check=True)
    actual = json.loads((output / "accuracy_detail.json").read_bytes())
    if set(actual) != set(expected) or len(actual) != 6:
        raise ValueError(f"{panel}: incomplete configuration coverage")
    failed = []
    for key, row in actual.items():
        print(f"{panel} {key}: measured {row['map50']:.4f}, archived {expected[key]:.4f}")
        if row["num_images"] != 100 or row["map50"] != expected[key]:
            failed.append(key)
    return failed


def main():
    """Run both panels and flag any numerical differences after reporting both sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    for panel in ("development", "holdout"):
        parser.add_argument(f"--{panel}-images", type=Path, help="Optional local val2017 JPEG directory")
    args = parser.parse_args()
    for model, digest in HASHES.items():
        if hashlib.sha256((MODELS / f"{model}_fp32.onnx").read_bytes()).hexdigest() != digest:
            raise ValueError(f"{model}: model checksum mismatch")
    with (BENCH / "pi4b_2gb_reference.csv").open(newline="") as file:
        development = {f"{r['model']}|{r['resolution']}|{r['precision']}": float(r["accuracy_map50"])
                       for r in csv.DictReader(file)}
    holdout = {k: v["map50"] for k, v in json.loads((BENCH / "holdout_accuracy.json").read_bytes()).items()}
    failures = []
    for panel, cache, expected in (("development", args.development_images, development),
                                   ("holdout", args.holdout_images, holdout)):
        failures.extend(evaluate(panel, prepare(panel, cache), expected))
    if failures:
        raise SystemExit(f"Numerical differences from the archive: {failures}. See the measured values above.")
    print("Verified 12/12 mAP50 values on two 100-image panels.")


if __name__ == "__main__":
    main()
