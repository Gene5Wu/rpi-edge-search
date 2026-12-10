# Resource-aware search for edge vision configurations

CS5491 Artificial Intelligence. Given four hardware queries, which YOLOv5 configuration should a Raspberry Pi 4B deploy under a 500 ms median inference limit, with or without a 140 MB peak-process-memory limit? The report studies 18 measured FP32 configurations. The detector weights are pretrained. Only development measurements are available to the simulated evaluator during search. A disjoint COCO image panel and a second hardware sweep assess the final choices.

[Final report (PDF)](report/final_report.pdf) · [Report source](report/final_report.tex)

## Reproduce the report on a laptop

Everything in the report is regenerated from archived measurements: no GPU, no detector and no Raspberry Pi are needed. The only requirements are Python 3.11 (tested with 3.11.7) and, for the PDF, XeLaTeX with Times New Roman installed.

### One command

```sh
python -m venv .venv
# Linux/macOS:        source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt

python scripts/reproduce_all.py
```

This runs the analysis, checks that every value the report quotes still reproduces, and prints the remaining steps. It takes roughly 15 seconds after installation and does **not** build the PDF: LaTeX is not part of the Python environment, so that step is left to you. Add `--self-check` to also run the numerical and evaluator test suite.

If a quoted value drifts, the script prints `FAIL` for that value and exits non-zero rather than quietly producing numbers that disagree with the prose.

### Build the PDF

Two passes are needed so the references settle:

```sh
cd report
xelatex -halt-on-error final_report.tex
xelatex -halt-on-error final_report.tex
```

Expected result: **four A4 pages in total, including references.** This requires XeLaTeX with Times New Roman installed. The prebuilt `report/final_report.pdf` is committed, so the report can be read without building it.

### Where each result comes from

| Result in the report | Produced by | Artefact |
|---|---|---|
| Figure 1, accuracy versus latency on the Pi | `final_experiment.py` | `results/final/deployment.pdf` |
| Table 1, random and greedy rows | `run_multiseed.py` | `results/final/{latency,joint}/multiseed.csv` |
| Table 1, NSC / MACs / parameter rows | `compare_proxies.py` | `results/final/{latency,joint}/proxies.csv` |
| Table 1, the two ablations | `run_multiseed.py --heuristic-ablations` | `results/final/{latency,joint}/multiseed.csv` |
| Table 2, selections and held-out accuracy | `final_experiment.py` | `results/final/summary.json` |
| §3, Spearman 1.000 / .943 / .878 | `compare_proxies.py` | `results/final/{latency,joint}/proxy_rank_correlation.csv` |
| §4, latency change 3.66 % / 24.34 %, memory 1.4 MB | computed in `final_experiment.py` | `benchmarks/pi_repeat.csv` vs `pi4b_2gb_reference.csv` |
| §4, held-out mAP@0.5 0.6065 / 0.5419 | `run_holdout.py` | `benchmarks/holdout_accuracy.json` |
| §4, 889.37 s physical sweep | measured once on the device | `benchmarks/pi_repeat.log` |
| §4, replay cost ≈ 0.1 ms | timed in `final_experiment.py` | `results/final/summary.json` |

### Manual steps

To watch each stage instead of using the wrapper:

```sh
python scripts/final_experiment.py      # tables, Figure 1 and summary.json
```

then build the PDF as described above. `final_experiment.py` writes the following under `results/final/`:

| Output | Expected result |
|---|---|
| `deployment.pdf` | Figure 1, accuracy versus median latency for 18 deployments |
| `latency/` and `joint/` | Table 1 inputs in `proxies.csv` and `multiseed.csv`, plus rank correlations. Budgets 1, 2, 3, 4, 8, 12; seeds 0–29 |
| `summary.json` | Table 2 selections (s/416/4 and s/320/4), 11 and 8 feasible, zero feasibility changes, held-out mAP@0.5 of 0.6065 and 0.5419, zero held-out regret |
| Replay timing in the summary | Median of 100 four-query searches after one warm-up with scorer and table in memory. Approximately 0.1 ms in the report environment; machine-dependent |

Random/greedy accuracy and regret are conditional on finding a feasible configuration. Always read them alongside the success rate. Blank accuracy cells indicate zero successes. The exhaustive oracle uses all 18 outcomes. Hardware costs are charged as distinct configuration queries in search; the archived 889.37 s wall time is for one complete physical sweep.

## Measurement provenance

Two kinds of measurement were combined, and they were taken on different machines.

**Detection accuracy** was evaluated on the author's laptop, from ONNX Runtime inference on the fixed COCO image panels. Accuracy does not depend on which CPU runs the inference, because the models, images and preprocessing are identical, so each accuracy value is shared across thread settings.

**Latency and peak memory** were measured on the target device, a **Raspberry Pi 4 Model B with 2 GB of RAM**, running **64-bit Raspberry Pi OS** (`Linux aarch64`, as recorded by the measurement script). Both archived sweeps on that board were performed by the author. Each configuration ran in its own process, so a large model could not inflate the reading taken after it.

`scripts/benchmark_pi.py` records the exact device model, operating system, Python and onnxruntime versions of the measuring machine in the CSV `notes` column. The two archived sweeps were collected before that field existed, so their notes record only `Linux aarch64`; a future sweep will carry the full string automatically. Model accuracy, by contrast, was produced with the ONNX exports described below.


## Data and implementation

- `benchmarks/pi4b_2gb_reference.csv` and `pi_repeat.csv` hold median/p95 latency, peak process memory and development accuracy for both hardware sweeps. `pi_repeat.log` records the repeated sweep's elapsed time. In these CSVs, `num_images=40` counts images provided to the timing script. Development accuracy used 100 images.
- `benchmarks/development_manifest.json` and `holdout_manifest.json` give image IDs and annotation counts. `holdout_accuracy.json` stores the six held-out COCO evaluations. Thread counts reuse the corresponding model/resolution accuracy.
- `configs/search_space.yaml` defines the wider design grid. `src/search_space.py` enumerates candidates and the drivers restrict comparisons to archived FP32 rows. `model_spec.py`, `nsc.py`, `resource_model.py` and `score.py` define the analytic score. `evaluator.py` caches observations and enforces the budget; `search.py` defines the policies.
- `scripts/run_multiseed.py` implements the random/greedy comparisons and ablations. `compare_proxies.py` replaces the accuracy proxy while preserving the search policy. `final_experiment.py` runs both, joins the independent measurements by configuration, and plots the physical measurements.
- For numerical and evaluator self-checks run `python scripts/reproduce.py --table benchmarks/pi4b_2gb_reference.csv --precisions fp32 --max-latency 500` (roughly 10–60 seconds). The unqualified legacy reproduce command uses synthetic data for pipeline development.

## Optional: regenerate the underlying measurements

The archives above are sufficient to reproduce the report. To collect new measurements, use a separate Python 3.11 environment with `pip install -r requirements-benchmark.txt` and `pip install PyYAML`. Obtain the [classic YOLOv5 v7.0](https://github.com/ultralytics/yolov5/releases/tag/v7.0) n and s FP32 dynamic-resolution ONNX exports. For example, in a separate export environment with PyTorch, check out the upstream v7.0 source and run from that checkout:

```sh
pip install -r requirements.txt
pip install onnx
python export.py --weights yolov5n.pt yolov5s.pt --include onnx --dynamic --opset 12 --device cpu
```

Place the two exports in this project's `models/` as `yolov5n_fp32.onnx` and `yolov5s_fp32.onnx`. Export and download times vary with the environment. The project's archived measurements used classic v7 weights. Quantized models and v5u checkpoints change the experiment.

From this project's root in the benchmark environment:

```sh
python scripts/prepare_coco_subset.py --num-images 100
python scripts/evaluate_accuracy.py --data data/coco_subset --models yolov5n yolov5s --resolutions 320 416 640 --precision fp32 --conf 0.001 --iou 0.65 --out results/accuracy
python scripts/run_holdout.py
```

The data preparation step downloads COCO annotations and the first 100 images sorted by ID. Confirm 100 development images and 714 annotations. The holdout driver uses positions 101–200, checks disjointness, downloads missing images and evaluates the six configurations. Expect 100 images, 746 annotations and six results in `data/holdout/accuracy_detail.json`. Model evaluation takes on the order of a minute per panel on the original laptop, plus downloads. The raw accuracy and hardware measurements may vary with software and hardware. No training step is used.

On a 64-bit Raspberry Pi 4B (2 GB), install the measurement dependencies (`onnxruntime`, `opencv-python`, `numpy<2`, `PyYAML` in a compatible Python environment). Copy the two models, development images and `results/accuracy/accuracy_map50.json` from the laptop. From the repository root run:

```sh
time -p python scripts/benchmark_pi.py --models-dir models --images-dir data/coco_subset/images --accuracy-json results/accuracy/accuracy_map50.json --models yolov5n yolov5s --precisions fp32 --num-images 40 --warmup 2 --repeats 2 --out results/pi_new.csv
```

This writes 18 rows. Each configuration gets its own process and 76 timed session calls. Repeat the command with a distinct output path for a second sweep. The measured repeat took 14 min 49 s. Preprocessing and postprocessing are outside the timer; peak memory is the per-process high-water mark.
