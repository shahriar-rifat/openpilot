#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np
from cereal import car, log, messaging
from msgq.visionipc import VisionIpcServer, VisionStreamType

from openpilot.common.params import Params
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.system.manager.process_config import managed_processes
from openpilot.tools.replay.lib.ui_helpers import Calibration, UP, get_blank_lid_overlay, plot_model
from openpilot.tools.sim.lib.camerad import rgb_to_nv12


FRAME_W = 1344
FRAME_H = 760
SENSOR_NAME = "os04c10"
DEFAULT_SENSOR = log.FrameData.ImageSensor.os04c10


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Feed a folder of frames into openpilot and save model outputs.")
  parser.add_argument("frame_dir", help="directory containing .png/.jpg frames")
  parser.add_argument("--output-dir", default="/data/model_out", help="directory for saved outputs")
  parser.add_argument("--fps", type=float, default=20.0, help="virtual frame rate for timestamps")
  parser.add_argument("--loop", action="store_true", help="loop over frames forever")
  parser.add_argument("--device-type", default="mici", choices=["mici", "tici"], help="device type for camera intrinsics")
  parser.add_argument("--wheelbase", type=float, default=2.7, help="wheelbase used for steering-angle estimate")
  parser.add_argument("--steer-ratio", type=float, default=15.0, help="steer ratio used for steering-angle estimate")
  parser.add_argument("--save-overlay", action="store_true", help="save lane/path overlay PNGs")
  parser.add_argument("--save-model-json", action="store_true", help="save full modelV2 JSON per frame")
  parser.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for model output per frame")
  return parser.parse_args()


def bgr_to_nv12(bgr: np.ndarray) -> bytes:
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  return rgb_to_nv12(rgb)


def load_frames(frame_dir: Path) -> list[Path]:
  exts = ("*.png", "*.jpg", "*.jpeg")
  frames = sorted(p for ext in exts for p in frame_dir.glob(ext))
  if not frames:
    raise FileNotFoundError(f"no image frames found in {frame_dir}")
  return frames


def sanitize_env() -> None:
  for key in ("DEBUG", "IMAGE", "BEAM", "NOOPT"):
    if key in os.environ:
      try:
        int(os.environ[key])
      except ValueError:
        os.environ.pop(key, None)


def publish_static_msgs(pm: messaging.PubMaster, device_type: str, frame_id: int) -> None:
  device_state = messaging.new_message("deviceState", valid=True)
  device_state.deviceState.started = True
  device_state.deviceState.deviceType = device_type
  pm.send("deviceState", device_state)

  panda_states = messaging.new_message("pandaStates", 1, valid=True)
  panda_states.pandaStates[0].ignitionLine = True
  panda_states.pandaStates[0].pandaType = log.PandaState.PandaType.uno
  pm.send("pandaStates", panda_states)

  live_calib = messaging.new_message("liveCalibration", valid=True)
  live_calib.liveCalibration.calStatus = log.LiveCalibrationData.Status.calibrated
  live_calib.liveCalibration.rpyCalib = [0.0, 0.0, 0.0]
  live_calib.liveCalibration.height = [1.22]
  pm.send("liveCalibration", live_calib)

  car_state = messaging.new_message("carState", valid=True)
  car_state.carState.vEgo = 8.0
  pm.send("carState", car_state)

  car_control = messaging.new_message("carControl", valid=True)
  pm.send("carControl", car_control)

  controls_state = messaging.new_message("controlsState", valid=True)
  pm.send("controlsState", controls_state)

  selfdrive_state = messaging.new_message("selfdriveState", valid=True)
  selfdrive_state.selfdriveState.enabled = False
  selfdrive_state.selfdriveState.experimentalMode = False
  pm.send("selfdriveState", selfdrive_state)

  dm_state = messaging.new_message("driverMonitoringState", valid=True)
  dm_state.driverMonitoringState.isRHD = False
  pm.send("driverMonitoringState", dm_state)

  live_delay = messaging.new_message("liveDelay", valid=True)
  live_delay.liveDelay.lateralDelay = 0.0
  pm.send("liveDelay", live_delay)

  road_state = messaging.new_message("roadCameraState", valid=True)
  road_state.roadCameraState.frameId = frame_id
  road_state.roadCameraState.sensor = DEFAULT_SENSOR
  road_state.roadCameraState.transform = [1.0, 0.0, 0.0,
                                          0.0, 1.0, 0.0,
                                          0.0, 0.0, 1.0]
  pm.send("roadCameraState", road_state)

  wide_state = messaging.new_message("wideRoadCameraState", valid=True)
  wide_state.wideRoadCameraState.frameId = frame_id
  wide_state.wideRoadCameraState.sensor = DEFAULT_SENSOR
  wide_state.wideRoadCameraState.transform = [1.0, 0.0, 0.0,
                                              0.0, 1.0, 0.0,
                                              0.0, 0.0, 1.0]
  pm.send("wideRoadCameraState", wide_state)


def save_json(path: Path, data: dict) -> None:
  path.write_text(json.dumps(data, indent=2, sort_keys=True))


def compute_confidence(model: log.ModelDataV2) -> float:
  brake_probs = list(model.meta.disengagePredictions.brakeDisengageProbs or [1.0])
  steer_probs = list(model.meta.disengagePredictions.steerOverrideProbs or [1.0])
  return (1.0 - max(brake_probs)) * (1.0 - max(steer_probs))


def estimate_steering_deg(curvature: float, wheelbase: float, steer_ratio: float) -> float:
  return math.degrees(math.atan(wheelbase * curvature)) * steer_ratio


def flatten_metrics(frame_path: Path, model: log.ModelDataV2, wheelbase: float, steer_ratio: float) -> dict[str, float | int | str]:
  desired_curvature = float(model.action.desiredCurvature)
  lane_probs = list(model.laneLineProbs)
  road_edge_stds = list(model.roadEdgeStds)

  metrics: dict[str, float | int | str] = {
    "frame_name": frame_path.name,
    "model_frame_id": int(model.frameId),
    "frame_drop_perc": float(model.frameDropPerc),
    "model_execution_time": float(model.modelExecutionTime),
    "desired_curvature": desired_curvature,
    "estimated_steering_deg": estimate_steering_deg(desired_curvature, wheelbase, steer_ratio),
    "desired_acceleration": float(model.action.desiredAcceleration),
    "should_stop": int(bool(model.action.shouldStop)),
    "confidence": compute_confidence(model),
  }

  for i, prob in enumerate(lane_probs):
    metrics[f"lane_line_prob_{i}"] = float(prob)
  for i, std in enumerate(road_edge_stds):
    metrics[f"road_edge_std_{i}"] = float(std)

  return metrics


def render_overlay(bgr: np.ndarray, model: log.ModelDataV2, calibration: Calibration, metrics: dict[str, float | int | str]) -> np.ndarray:
  rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  top_down = (None, get_blank_lid_overlay(UP))
  plot_model(model, rgb, calibration, top_down)
  out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

  lines = [
    f"confidence: {metrics['confidence']:.3f}",
    f"desired_curvature: {metrics['desired_curvature']:.6f}",
    f"estimated_steering_deg: {metrics['estimated_steering_deg']:.3f}",
    f"frame_drop_perc: {metrics['frame_drop_perc']:.2f}",
    f"lane_probs: {[round(float(metrics[f'lane_line_prob_{i}']), 3) for i in range(4)]}",
  ]

  for i, text in enumerate(lines):
    cv2.putText(out, text, (20, 40 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, text, (20, 40 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)

  return out


def wait_for_model(sm: messaging.SubMaster, expected_frame_id: int, timeout: float) -> log.ModelDataV2 | None:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    sm.update(100)
    if sm.updated["modelV2"] and sm["modelV2"].frameId >= expected_frame_id:
      return sm["modelV2"]
  return None


def main() -> None:
  args = parse_args()
  sanitize_env()

  frame_dir = Path(args.frame_dir).expanduser().resolve()
  output_dir = Path(args.output_dir).expanduser().resolve()
  overlay_dir = output_dir / "overlay_png"
  model_json_dir = output_dir / "model_json"
  metrics_path = output_dir / "metrics.csv"
  failures_path = output_dir / "failures.log"

  output_dir.mkdir(parents=True, exist_ok=True)
  if args.save_overlay:
    overlay_dir.mkdir(parents=True, exist_ok=True)
  if args.save_model_json:
    model_json_dir.mkdir(parents=True, exist_ok=True)

  frames = load_frames(frame_dir)
  camera = DEVICE_CAMERAS[(args.device_type, SENSOR_NAME)]
  calibration = Calibration(FRAME_W * FRAME_H, np.asarray([0.0, 0.0, 0.0]), camera.fcam.intrinsics, 1.0)

  params = Params()
  cp = car.CarParams(notCar=True, wheelbase=args.wheelbase, steerRatio=args.steer_ratio)
  cp.openpilotLongitudinalControl = False
  params.put("CarParams", cp.to_bytes())
  params.put("CarParamsPersistent", cp.to_bytes())

  managed_processes["modeld"].start()

  pm = messaging.PubMaster([
    "deviceState", "pandaStates", "liveCalibration", "carState", "carControl",
    "controlsState", "selfdriveState", "driverMonitoringState", "liveDelay",
    "roadCameraState", "wideRoadCameraState",
  ])
  sm = messaging.SubMaster(["modelV2"])

  vipc = VisionIpcServer("camerad")
  vipc.create_buffers(VisionStreamType.VISION_STREAM_ROAD, 20, FRAME_W, FRAME_H)
  vipc.create_buffers(VisionStreamType.VISION_STREAM_WIDE_ROAD, 20, FRAME_W, FRAME_H)
  vipc.start_listener()

  metrics_fields = [
    "frame_name", "model_frame_id", "frame_drop_perc", "model_execution_time",
    "desired_curvature", "estimated_steering_deg", "desired_acceleration", "should_stop",
    "confidence",
    "lane_line_prob_0", "lane_line_prob_1", "lane_line_prob_2", "lane_line_prob_3",
    "road_edge_std_0", "road_edge_std_1",
  ]

  running = True

  def stop(_signum, _frame):
    nonlocal running
    running = False

  signal.signal(signal.SIGINT, stop)
  signal.signal(signal.SIGTERM, stop)

  frame_id = 0
  interval = 1.0 / args.fps

  with metrics_path.open("w", newline="") as metrics_file, failures_path.open("w") as failures_file:
    writer = csv.DictWriter(metrics_file, fieldnames=metrics_fields)
    writer.writeheader()

    try:
      while running:
        for frame_path in frames:
          if not running:
            break

          bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
          if bgr is None:
            failures_file.write(f"{frame_path.name},read_failed\n")
            failures_file.flush()
            frame_id += 1
            continue

          bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
          nv12 = bgr_to_nv12(bgr)

          timestamp_ns = int(frame_id * interval * 1e9)
          vipc.send(VisionStreamType.VISION_STREAM_ROAD, nv12, frame_id, timestamp_ns, timestamp_ns)
          vipc.send(VisionStreamType.VISION_STREAM_WIDE_ROAD, nv12, frame_id, timestamp_ns, timestamp_ns)
          publish_static_msgs(pm, args.device_type, frame_id)

          model = wait_for_model(sm, frame_id, args.timeout)
          if model is None:
            failures_file.write(f"{frame_path.name},timeout_waiting_for_model,{frame_id}\n")
            failures_file.flush()
            frame_id += 1
            continue

          metrics = flatten_metrics(frame_path, model, args.wheelbase, args.steer_ratio)
          writer.writerow(metrics)
          metrics_file.flush()

          if args.save_model_json:
            save_json(model_json_dir / f"{frame_id:06d}_{frame_path.stem}.json", model.to_dict())

          if args.save_overlay:
            overlay = render_overlay(bgr, model, calibration, metrics)
            cv2.imwrite(str(overlay_dir / f"{frame_id:06d}_{frame_path.stem}.png"), overlay)

          frame_id += 1
          time.sleep(interval)

        if not args.loop:
          break
    finally:
      managed_processes["modeld"].stop()


if __name__ == "__main__":
  main()
