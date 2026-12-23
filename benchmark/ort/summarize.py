"""Count the detections, compare the NPU with the CPU and write benchmark-<model>.json.

python3 summarize.py <directory with the pulled out/ files> <result directory> <device> <soc> <android>
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EP_NEUROPILOT = "0.4.0"
INPUTS = {"yolox_s": "640x640", "detic": "600x800"}


def yolox_detections(prefix):
    """Boxes (x1, y1, x2, y2) and classes with the sample thresholds: score 0.4, IoU 0.45."""
    output = np.fromfile(f"{prefix}.output.bin", np.float32).reshape(8400, 85)
    grids, strides = [], []
    for stride in (8, 16, 32):
        size = 640 // stride
        y, x = np.mgrid[:size, :size]
        grids.append(np.stack([x, y], 2).reshape(-1, 2))
        strides.append(np.full((size * size, 1), stride))
    grids, strides = np.concatenate(grids), np.concatenate(strides)
    center, size = (output[:, :2] + grids) * strides, np.exp(output[:, 2:4]) * strides
    scores = output[:, 4:5] * output[:, 5:]
    boxes, classes = [], []
    for c in range(scores.shape[1]):
        keep = scores[:, c] > 0.4
        if not keep.any():
            continue
        xywh = np.hstack([center[keep] - size[keep] / 2, size[keep]])
        for i in np.ravel(cv2.dnn.NMSBoxes(xywh.tolist(), scores[keep, c].tolist(), 0.4, 0.45)):
            boxes.append([*xywh[i, :2], *(xywh[i, :2] + xywh[i, 2:])])
            classes.append(c)
    return np.array(boxes).reshape(-1, 4), np.array(classes)


def detic_detections(prefix):
    """Boxes and classes with a score of 0.5 or more."""
    boxes = np.fromfile(f"{prefix}.pred_boxes.bin", np.float32).reshape(-1, 4)
    scores = np.fromfile(f"{prefix}.scores.bin", np.float32)
    classes = np.fromfile(f"{prefix}.pred_classes.bin", np.int64 if classes_are_int64(prefix, len(scores)) else np.float32)
    keep = scores >= 0.5
    return boxes[keep], classes[keep]


def classes_are_int64(prefix, count):
    return Path(f"{prefix}.pred_classes.bin").stat().st_size == count * 8


def agreement(reference, other):
    """One-to-one matches by descending box IoU (minimum 0.5): matches with the same class, mean IoU."""
    (a, class_a), (b, class_b) = reference, other
    if not len(a) or not len(b):
        return 0, 0.0
    overlap = np.prod(np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)
    iou = overlap / (area(a)[:, None] + area(b)[None] - overlap)
    same, values = 0, []
    while iou.max() >= 0.5:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        values.append(iou[i, j])
        same += class_a[i] == class_b[j]
        iou[i], iou[:, j] = -1, -1
    return int(same), float(np.mean(values)) if values else 0.0


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    for model, size in INPUTS.items():
        detect = yolox_detections if model == "yolox_s" else detic_detections
        runs = [json.loads(p.read_text()) for p in sorted(source.glob(f"{model}-*.json"))]
        reference = detect(source / f"{model}-cpu-t8")
        results = []
        for run in runs:
            found = detect(source / f"{model}-{run['device']}-t{run['threads']}")
            same, iou = agreement(reference, found)
            results.append({
                "env_name": "ONNX Runtime CPU" if run["device"] == "cpu" else "ONNX Runtime NeuroPilot",
                "threads": run["threads"] or "default",
                "mean_ms": run["mean_ms"], "times_ms": run["times_ms"], "nodes": run["nodes"],
                "detections": len(found[1]), "same_class_as_cpu": same, "mean_iou_with_cpu": round(iou, 4),
            })
            print(f"{model:8} {results[-1]['env_name']:24} threads={results[-1]['threads']!s:8}"
                  f"{run['mean_ms']:9.1f} ms  detections={len(found[1])} same class={same} IoU={iou:.4f} {run['nodes']}")
        (target / f"benchmark-{model}.json").write_text(json.dumps({
            "model": model, "input": size, "device": sys.argv[3], "soc": sys.argv[4], "android": sys.argv[5],
            "onnxruntime": runs[0]["onnxruntime"], "onnxruntime_ep_neuropilot": EP_NEUROPILOT,
            "runs": len(runs[0]["times_ms"]), "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
