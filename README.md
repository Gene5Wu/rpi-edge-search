# Resource-aware search for edge vision configurations

CS5491 Artificial Intelligence. Given four hardware queries, which YOLOv5 configuration should a Raspberry Pi 4B deploy under a 500 ms median inference limit, with or without a 140 MiB peak-process-memory limit? The report studies 18 measured FP32 configurations. The detector weights are pretrained. Only development measurements are available to the simulated evaluator during search. A disjoint COCO image panel and a second hardware sweep assess the final choices.

[Final report (PDF)](report/final_report.pdf) · [Report source](report/final_report.tex)

## Start here: reproduce the final project on a laptop

Run the commands from the repository root. Use 64-bit Python 3.11 and Git. The first run needs internet for Python packages and COCO JPEGs. Both measured FP32 ONNX files and the COCO annotation subsets are included. No training, GPU, API account or Raspberry Pi is required for steps 1–3.

### 1. Clone and install

On Windows PowerShell:

```powershell
git clone https://github.com/Gene5Wu/rpi-edge-search.git
cd rpi-edge-search
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements-laptop.txt
```

On Linux or macOS with a compatible CPython 3.11 wheel for each dependency:

```sh
git clone https://github.com/Gene5Wu/rpi-edge-search.git
cd rpi-edge-search
python3.11 -m venv .venv
. .venv/bin/activate
export PYTHONUTF8=1
python -m pip install -r requirements-laptop.txt
```

To reproduce a graded revision, run `git checkout <submitted-commit>` in the cloned directory, substituting the hash on Canvas. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for installation and all Python commands below.

### 2. Regenerate Figure 1, Tables 1–2 and the search comparisons

```sh
python scripts/reproduce_all.py --self-check
```

This reads both archived Pi sweeps and held-out accuracies, regenerates the plot and numerical tables, and checks six headline values and the evaluator self-checks. Allow roughly a minute after installation. The PDF uses the regenerated figure; its typeset tables can be checked against the files listed below.

### 3. Re-evaluate both accuracy panels from images

```sh
python scripts/reproduce_accuracy.py
```

The script verifies the two model hashes, prepares the original COCO val2017 images, runs both detectors at 320, 416 and 640 pixels, and compares each mAP@0.5 with the archive at four decimal places. It caches JPEGs in `data/development/images` and `data/holdout/images`. For existing val2017 JPEGs, add `--development-images PATH --holdout-images PATH`; the paths may point to the same full val2017 directory. Each panel has 100 images; the respective annotation counts are 714 and 746. Budget a few minutes for inference on the original laptop, plus downloads. The expected final line is `Verified 12/12 mAP50 values on two 100-image panels.` Detector outputs are in `results/accuracy/{development,holdout}/accuracy_detail.json`.

| Panel and model | 320 px | 416 px | 640 px |
|---|---:|---:|---:|
| Development, YOLOv5n | 0.4607 | 0.4918 | 0.5193 |
| Development, YOLOv5s | 0.5977 | 0.6331 | 0.6789 |
| Holdout, YOLOv5n | 0.4092 | 0.4804 | 0.5448 |
| Holdout, YOLOv5s | 0.5419 | 0.6065 | 0.6504 |

### Repeat the original laptop timing experiment

After step 3, run:

```sh
python scripts/benchmark_pi.py --source laptop --models-dir models/measured --images-dir data/development/images --accuracy-json results/accuracy/development/accuracy_map50.json --models yolov5n yolov5s --precisions fp32 --num-images 60 --warmup 2 --repeats 2 --out results/laptop_new.csv
```

Expect 18 rows and 116 timed inferences per configuration, using 1, 2 and 4 CPU threads. Allow a few minutes. Compare the schema and configuration IDs against `benchmarks/laptop_fp32.csv`. Latency and memory depend on the measuring machine. The final report's deployment limits use the two Raspberry Pi CSVs.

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
| §3, Spearman 1.000 / 0.943 / 0.878 | `compare_proxies.py` | `results/final/{latency,joint}/proxy_rank_correlation.csv` |
| §4, latency change 3.66 % / 24.34 %, memory 1.4 MiB | paired comparison of the two CSVs | `benchmarks/pi_repeat.csv` vs `pi4b_2gb_reference.csv` |
| §4, held-out mAP@0.5 0.6065 / 0.5419 | `reproduce_accuracy.py` | `results/accuracy/holdout/accuracy_detail.json` (reference: `benchmarks/holdout_accuracy.json`) |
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

| Role | Hardware and software |
|---|---|
| Laptop for accuracy, search replay and laptop timing | HP OMEN by HP Gaming Laptop 16-wf0xxx (firmware-reported model family), Intel Core i9-13900HX, 16 GB RAM, Windows 11 Home (64-bit; build 26200 at verification). The installed NVIDIA GeForce RTX 4060 Laptop GPU was unused. Original detector inference used Python 3.11.7 and ONNX Runtime 1.18.1 with CPUExecutionProvider. |
| Target for latency and peak memory | Raspberry Pi 4 Model B, 2 GB RAM, 64-bit Linux (aarch64). The archived CSVs record the architecture; the exact OS release, Python and ONNX Runtime versions on the board were not recorded. |

Each model/resolution pair was evaluated once per image panel on the laptop. Thread-count configurations reuse that accuracy by design. Both Pi sweeps used a separate process per configuration. Pi memory values use the Linux process high-water mark in MiB (the archived column is named `memory_mb`).

## Data and implementation

- `benchmarks/pi4b_2gb_reference.csv` and `pi_repeat.csv` hold median/p95 latency, peak process memory and development accuracy for both hardware sweeps. `pi_repeat.log` records the repeated sweep's elapsed time. In these CSVs, `num_images=40` counts images provided to the timing script. Development accuracy used 100 images.
- `benchmarks/development_manifest.json` and `holdout_manifest.json` give image IDs and annotation counts. `holdout_accuracy.json` stores the six held-out COCO evaluations. Thread counts reuse the corresponding model/resolution accuracy.
- `configs/search_space.yaml` defines the wider design grid. `src/search_space.py` enumerates candidates and the drivers restrict comparisons to archived FP32 rows. `model_spec.py`, `nsc.py`, `resource_model.py` and `score.py` define the analytic score. `evaluator.py` caches observations and enforces the budget; `search.py` defines the policies.
- `scripts/run_multiseed.py` implements the random/greedy comparisons and ablations. `compare_proxies.py` replaces the accuracy proxy while preserving the search policy. `final_experiment.py` runs both, joins the independent measurements by configuration, and plots the physical measurements.
- For numerical and evaluator self-checks run `python scripts/reproduce.py --table benchmarks/pi4b_2gb_reference.csv --precisions fp32 --max-latency 500` (roughly 10–60 seconds). The unqualified legacy reproduce command uses synthetic data for pipeline development.

## Optional: repeat the physical Raspberry Pi sweep

Copy the two ONNX files from `models/measured/`, the prepared development images and `results/accuracy/development/accuracy_map50.json` to the same relative paths on the Pi. Use the repository code with a compatible 64-bit Python environment containing ONNX Runtime, OpenCV, NumPy and PyYAML. Run from the project root:

```sh
time -p python scripts/benchmark_pi.py --models-dir models/measured --images-dir data/development/images --accuracy-json results/accuracy/development/accuracy_map50.json --models yolov5n yolov5s --precisions fp32 --num-images 40 --warmup 2 --repeats 2 --out results/pi_new.csv
```

This writes 18 rows, with 76 timed inferences per configuration. Repeat with a distinct output path for a second sweep. The archived repeat took 14 min 49 s. Each timer covers a single inference; image loading and postprocessing are outside the timer.
