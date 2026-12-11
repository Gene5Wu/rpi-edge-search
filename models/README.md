# Measured detectors

`measured/` contains the two dynamic-resolution FP32 ONNX graphs used for the reported measurements. They are included in an ordinary Git clone. The accuracy runner checks their SHA-256 hashes before inference.

| File | SHA-256 |
|---|---|
| yolov5n_fp32.onnx | 8ffc2ac1e11edcfed7aa5c7321b1eba6c0ef21ac706663a74f983678b1d7688e |
| yolov5s_fp32.onnx | 9bffdefd262dc106f027b2774374285aee67f2b8bfe08694f2f348d4af53a26c |

The pretrained classic YOLOv5 checkpoints are by Ultralytics. The repository's `download_models.py` documents the original PyTorch Hub loading and ONNX export procedure. The exact Hub revision used for export was not recorded. The measured exports avoid this dependency for reproduction. Upstream sources: [YOLOv5 v7.0 weights and source](https://github.com/ultralytics/yolov5/releases/tag/v7.0) and [YOLOv5 Hub implementation](https://github.com/ultralytics/yolov5). The upstream v7.0 and locally cached Hub license texts are included alongside the graphs.
