"""Evaluate the six measured FP32 detectors/settings on 100 new COCO val2017 images."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import cv2


def write_json(path, data):
    """Save a human-readable subset description."""
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def image_ok(path, meta):
    """Check decoded dimensions against COCO metadata."""
    if not path.is_file():
        return False
    image = cv2.imread(str(path))
    return image is not None and image.shape[:2] == (meta["height"], meta["width"])


def fetch_image(meta, target, local_images):
    """Reuse a valid image or atomically download its COCO original with retries."""
    if image_ok(target, meta):
        return
    name = meta["file_name"]
    local = local_images / name if local_images else None
    if local and image_ok(local, meta):
        shutil.copyfile(local, target)
        return
    url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}"
    curl = shutil.which("curl")
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        candidate = Path(staging) / name
        for attempt in range(4):
            try:
                if attempt % 2 and curl:
                    subprocess.run([curl, "--fail", "--silent", "--show-error",
                                    "--max-time", "60", "--output", str(candidate), url], check=True)
                else:
                    with urlopen(url, timeout=40) as source, candidate.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                        size = source.headers.get("Content-Length")
                        if size is not None and dest.tell() != int(size):
                            raise ValueError("Incomplete download")
                if not image_ok(candidate, meta):
                    raise ValueError("Downloaded image has invalid dimensions")
                candidate.replace(target)
                return
            except (OSError, ValueError, HTTPException, subprocess.CalledProcessError) as error:
                if attempt == 3:
                    raise RuntimeError(f"Could not download {url} after four attempts") from error
                time.sleep(2 ** attempt)


def main():
    """Construct the disjoint panel and verify all six detector evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--local-images", type=Path, help="Existing val2017 image directory")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    folder = repo / "data/holdout"
    images_dir = folder / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    coco = json.loads((repo / "data/_coco_cache/instances_val2017.json").read_text(encoding="utf-8"))
    development = json.loads((repo / "data/coco_subset/manifest.json").read_text(encoding="utf-8"))
    selected = sorted(coco["images"], key=lambda img: img["id"])[100:200]
    ids = {img["id"] for img in selected}
    if len(ids) != 100 or ids.intersection(development["image_ids"]):
        raise ValueError("Expected 100 distinct images disjoint from the development set")
    annotations = [ann for ann in coco["annotations"] if ann["image_id"] in ids]
    subset = {key: coco[key] for key in ("info", "licenses", "categories")}
    subset.update(images=selected, annotations=annotations)
    write_json(folder / "annotations.json", subset)
    write_json(folder / "manifest.json", {
        "dataset": "COCO val2017", "selection": "ascending image ID, positions 101 to 200 inclusive",
        "num_images": len(ids), "num_annotations": len(annotations), "image_ids": sorted(ids),
    })
    print(f"Prepared {len(ids)} disjoint images and {len(annotations)} annotations.", flush=True)
    if args.manifest_only:
        return
    def prepare_image(meta):
        fetch_image(meta, images_dir / meta["file_name"], args.local_images)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for index, _ in enumerate(workers.map(prepare_image, selected), 1):
            if index % 10 == 0:
                print(f"Images ready: {index}/100", flush=True)
    models = ["yolov5n", "yolov5s"]
    resolutions = ["320", "416", "640"]
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        subprocess.run([
            sys.executable, str(repo / "scripts/evaluate_accuracy.py"),
            "--data", str(folder), "--models-dir", str(repo / "models"), "--models", *models,
            "--resolutions", *resolutions, "--precision", "fp32", "--conf", "0.001",
            "--iou", "0.65", "--out", temp,
        ], check=True)
        details = json.loads((Path(temp) / "accuracy_detail.json").read_text(encoding="utf-8"))
        expected = {f"{model}|{resolution}|fp32" for model in models for resolution in resolutions}
        if set(details) != expected or any(row["num_images"] != 100 for row in details.values()):
            raise ValueError("Expected six complete results on the same 100 images")
        for name in ("accuracy_map50.json", "accuracy_detail.json"):
            (Path(temp) / name).replace(folder / name)
    print(f"Verified 6/6 results: {folder / 'accuracy_detail.json'}")


if __name__ == "__main__":
    main()
