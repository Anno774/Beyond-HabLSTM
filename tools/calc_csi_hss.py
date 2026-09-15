#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np


def contingency_counts(pred_event: np.ndarray, true_event: np.ndarray) -> Tuple[int, int, int, int]:
    pred_flat = pred_event.astype(bool).ravel()
    true_flat = true_event.astype(bool).ravel()

    a = int(np.sum(pred_flat & true_flat))
    b = int(np.sum(pred_flat & ~true_flat))
    c = int(np.sum(~pred_flat & true_flat))
    d = int(np.sum(~pred_flat & ~true_flat))
    return a, b, c, d


def calc_csi(a: int, b: int, c: int) -> float:
    denom = a + b + c
    if denom == 0:
        return float("nan")
    return a / denom


def calc_hss(a: int, b: int, c: int, d: int) -> float:
    denom = (a + c) * (c + d) + (a + b) * (b + d)
    if denom == 0:
        return float("nan")
    return 2.0 * (a * d - b * c) / denom


def safe_float(value: float):
    if np.isfinite(value):
        return float(value)
    return None


def evaluate_threshold(preds: np.ndarray, trues: np.ndarray, threshold: float) -> Dict:
    pred_event = preds >= threshold
    true_event = trues >= threshold

    a, b, c, d = contingency_counts(pred_event, true_event)
    csi = calc_csi(a, b, c)
    hss = calc_hss(a, b, c, d)

    result = {
        "threshold": float(threshold),
        "overall": {
            "counts": {"a_hit": a, "b_false_alarm": b, "c_miss": c, "d_correct_negative": d},
            "csi": safe_float(csi),
            "hss": safe_float(hss),
            "event_rate_true": safe_float(float(np.mean(true_event))),
            "event_rate_pred": safe_float(float(np.mean(pred_event))),
        },
        "per_lead_time": [],
    }

    # Assume dimension order starts with batch/time if available.
    if preds.ndim >= 2:
        lead_dim = preds.shape[1]
        for t in range(lead_dim):
            pred_t = preds[:, t]
            true_t = trues[:, t]
            pred_event_t = pred_t >= threshold
            true_event_t = true_t >= threshold
            a_t, b_t, c_t, d_t = contingency_counts(pred_event_t, true_event_t)
            result["per_lead_time"].append(
                {
                    "lead_index": t,
                    "counts": {
                        "a_hit": a_t,
                        "b_false_alarm": b_t,
                        "c_miss": c_t,
                        "d_correct_negative": d_t,
                    },
                    "csi": safe_float(calc_csi(a_t, b_t, c_t)),
                    "hss": safe_float(calc_hss(a_t, b_t, c_t, d_t)),
                    "event_rate_true": safe_float(float(np.mean(true_event_t))),
                    "event_rate_pred": safe_float(float(np.mean(pred_event_t))),
                }
            )

    return result


def save_json(path: str, data: Dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_overall_csv(path: str, metrics: List[Dict]):
    fieldnames = [
        "threshold",
        "a_hit",
        "b_false_alarm",
        "c_miss",
        "d_correct_negative",
        "event_rate_true",
        "event_rate_pred",
        "csi",
        "hss",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in metrics:
            ov = item["overall"]
            row = {
                "threshold": item["threshold"],
                "a_hit": ov["counts"]["a_hit"],
                "b_false_alarm": ov["counts"]["b_false_alarm"],
                "c_miss": ov["counts"]["c_miss"],
                "d_correct_negative": ov["counts"]["d_correct_negative"],
                "event_rate_true": ov["event_rate_true"],
                "event_rate_pred": ov["event_rate_pred"],
                "csi": ov["csi"],
                "hss": ov["hss"],
            }
            writer.writerow(row)


def save_lead_csv(path: str, metrics: List[Dict]):
    fieldnames = [
        "threshold",
        "lead_index",
        "a_hit",
        "b_false_alarm",
        "c_miss",
        "d_correct_negative",
        "event_rate_true",
        "event_rate_pred",
        "csi",
        "hss",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in metrics:
            thr = item["threshold"]
            for lead in item["per_lead_time"]:
                row = {
                    "threshold": thr,
                    "lead_index": lead["lead_index"],
                    "a_hit": lead["counts"]["a_hit"],
                    "b_false_alarm": lead["counts"]["b_false_alarm"],
                    "c_miss": lead["counts"]["c_miss"],
                    "d_correct_negative": lead["counts"]["d_correct_negative"],
                    "event_rate_true": lead["event_rate_true"],
                    "event_rate_pred": lead["event_rate_pred"],
                    "csi": lead["csi"],
                    "hss": lead["hss"],
                }
                writer.writerow(row)


def run_for_model(model_dir: str, thresholds: List[float]) -> bool:
    saved_dir = os.path.join(model_dir, "saved")
    preds_path = os.path.join(saved_dir, "preds.npy")
    trues_path = os.path.join(saved_dir, "trues.npy")

    if not (os.path.isfile(preds_path) and os.path.isfile(trues_path)):
        print(f"[skip] {model_dir}: missing preds.npy or trues.npy")
        return False

    preds = np.load(preds_path)
    trues = np.load(trues_path)
    original_shape = preds.shape

    if preds.shape != trues.shape:
        print(f"[skip] {model_dir}: shape mismatch preds{preds.shape} vs trues{trues.shape}")
        return False

    # Blue algae event metrics are defined on the NDVI channel only.
    # Saved tensors may contain exogenous channels: [NDVI, Temperature, WindU, WindV].
    ndvi_channel_selected = False
    if preds.ndim == 5 and preds.shape[2] > 1:
        preds = preds[:, :, 0:1]
        trues = trues[:, :, 0:1]
        ndvi_channel_selected = True

    metrics = [evaluate_threshold(preds, trues, t) for t in thresholds]

    json_path = os.path.join(saved_dir, "csi_hss_thresholds.json")
    csv_overall_path = os.path.join(saved_dir, "csi_hss_overall.csv")
    csv_lead_path = os.path.join(saved_dir, "csi_hss_per_lead.csv")

    save_json(
        json_path,
        {
            "model": os.path.basename(model_dir),
            "original_preds_shape": list(original_shape),
            "preds_shape": list(preds.shape),
            "evaluated_channel": "NDVI",
            "ndvi_channel_selected": ndvi_channel_selected,
            "thresholds": [float(t) for t in thresholds],
            "metrics": metrics,
        },
    )
    save_overall_csv(csv_overall_path, metrics)
    save_lead_csv(csv_lead_path, metrics)

    print(f"[ok] {model_dir}")
    print(f"     saved: {json_path}")
    print(f"     saved: {csv_overall_path}")
    print(f"     saved: {csv_lead_path}")
    return True


def parse_args():
    parser = argparse.ArgumentParser(description="Compute CSI/HSS for saved blue algae predictions")
    parser.add_argument(
        "--results_root",
        default="results",
        help="Root directory containing model result subfolders",
    )
    parser.add_argument(
        "--model_glob",
        default="blue_algae_*",
        help="Glob pattern for model folders under results_root",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[100, 150, 200],
        help="Intensity thresholds for event binarization",
    )
    parser.add_argument(
        "--thresholds_raw_255",
        nargs="+",
        type=float,
        default=None,
        help="Raw 0-255 thresholds (e.g., 100 150 200). If set, values are converted by /255.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    thresholds = args.thresholds
    if args.thresholds_raw_255 is not None:
        thresholds = [t / 255.0 for t in args.thresholds_raw_255]
        print(f"Using raw 0-255 thresholds: {args.thresholds_raw_255}")
        print(f"Converted normalized thresholds: {thresholds}")

    model_dirs = sorted(glob.glob(os.path.join(args.results_root, args.model_glob)))

    if not model_dirs:
        print(f"No model dirs matched: {os.path.join(args.results_root, args.model_glob)}")
        return

    total = 0
    success = 0
    for model_dir in model_dirs:
        if not os.path.isdir(model_dir):
            continue
        total += 1
        if run_for_model(model_dir, thresholds):
            success += 1

    print(f"Done. processed={total}, success={success}, failed_or_skipped={total - success}")


if __name__ == "__main__":
    main()
