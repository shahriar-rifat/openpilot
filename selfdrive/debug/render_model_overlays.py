#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.tools.replay.lib.ui_helpers import Calibration, UP, get_blank_lid_overlay, plot_model


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Render paper-ready overlay PNGs from saved model outputs.")
  parser.add_argument("frame_dir", help="directory containing original .png/.jpg frames")
  parser.add_argument("model_out_dir", help="directory copied back from device, containing metrics.csv and model_json/")
  parser.add_argument("--output-dir", default="~/comma_overlay_out", help="directory for rendered PNGs")
  parser.add_argument("--device-type", default="mici", choices=["mici", "tici"], help="device type for camera intrinsics")
  parser.add_argument("--sensor-name", default="os04c10", help="sensor name for camera intrinsics")
  parser.add_argument("--topdown", action="store_true", help="save a top-down panel alongside the camera overlay")
  return parser.parse_args()


def load_frames(frame_dir: Path) -> dict[str, Path]:
  exts = ("*.png", "*.jpg", "*.jpeg")
  paths = sorted(p for ext in exts for p in frame_dir.glob(ext))
  if not paths:
    raise FileNotFoundError(f"no image frames found in {frame_dir}")
  return {p.name: p for p in paths}


def dict_to_namespace(obj: Any) -> Any:
  if isinstance(obj, dict):
    return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in obj.items()})
  if isinstance(obj, list):
    return [dict_to_namespace(v) for v in obj]
  return obj


def render_overlay(bgr: np.ndarray, model_obj: Any, metrics: dict[str, str], calibration: Calibration) -> tuple[np.ndarray, np.ndarray]:
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  topdown_grid = get_blank_lid_overlay(UP)
  plot_model(model_obj, rgb, calibration, (None, topdown_grid))
  overlay_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

  lines = [
    f"frame: {metrics['frame_name']}",
    f"confidence: {float(metrics['confidence']):.3f}",
    f"desired_curvature: {float(metrics['desired_curvature']):.6f}",
    f"estimated_steering_deg: {float(metrics['estimated_steering_deg']):.3f}",
    f"frame_drop_perc: {float(metrics['frame_drop_perc']):.2f}",
    f"lane_probs: {[round(float(metrics[f'lane_line_prob_{i}']), 3) for i in range(4)]}",
  ]

  for i, text in enumerate(lines):
    y = 40 + i * 34
    cv2.putText(overlay_bgr, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(overlay_bgr, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)

  palette = np.zeros((256, 3), dtype=np.uint8)
  palette[1] = (255, 0, 0)
  palette[2] = (0, 255, 0)
  palette[3] = (0, 0, 255)
  palette[4] = (255, 255, 0)
  palette[110] = (110, 110, 110)
  palette[255] = (255, 255, 255)
  topdown_bgr = palette[topdown_grid.T]

  return overlay_bgr, topdown_bgr


def main() -> None:
  args = parse_args()
  frame_dir = Path(args.frame_dir).expanduser().resolve()
  model_out_dir = Path(args.model_out_dir).expanduser().resolve()
  output_dir = Path(args.output_dir).expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  overlay_dir = output_dir / "overlay_png"
  overlay_dir.mkdir(parents=True, exist_ok=True)
  topdown_dir = output_dir / "topdown_png"
  if args.topdown:
    topdown_dir.mkdir(parents=True, exist_ok=True)

  frames_by_name = load_frames(frame_dir)
  metrics_path = model_out_dir / "metrics.csv"
  model_json_dir = model_out_dir / "model_json"

  camera = DEVICE_CAMERAS[(args.device_type, args.sensor_name)]
  calibration = Calibration(camera.fcam.width * camera.fcam.height, np.asarray([0.0, 0.0, 0.0]), camera.fcam.intrinsics, 1.0)

  with metrics_path.open() as f:
    reader = csv.DictReader(f)
    for row in reader:
      frame_name = row["frame_name"]
      frame_id = int(row["frame_id"])
      source_frame = frames_by_name.get(frame_name)
      if source_frame is None:
        continue

      json_name = f"{frame_id:06d}_{Path(frame_name).stem}.json"
      json_path = model_json_dir / json_name
      if not json_path.exists():
        continue

      model_data = json.loads(json_path.read_text())
      model_obj = dict_to_namespace(model_data)

      bgr = cv2.imread(str(source_frame), cv2.IMREAD_COLOR)
      if bgr is None:
        continue
      bgr = cv2.resize(bgr, (camera.fcam.width, camera.fcam.height), interpolation=cv2.INTER_AREA)

      overlay_bgr, topdown_bgr = render_overlay(bgr, model_obj, row, calibration)
      cv2.imwrite(str(overlay_dir / f"{frame_id:06d}_{Path(frame_name).stem}.png"), overlay_bgr)

      if args.topdown:
        cv2.imwrite(str(topdown_dir / f"{frame_id:06d}_{Path(frame_name).stem}.png"), topdown_bgr)


if __name__ == "__main__":
  main()
