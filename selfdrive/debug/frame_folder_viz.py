#!/usr/bin/env python3
import argparse
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np
from cereal import car, log, messaging
from msgq.visionipc import VisionIpcServer, VisionStreamType

from openpilot.common.params import Params
from openpilot.system.manager.process_config import managed_processes
from openpilot.tools.sim.lib.camerad import rgb_to_nv12


FRAME_W = 1344
FRAME_H = 760
DEFAULT_SENSOR = log.FrameData.ImageSensor.os04c10


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Feed a folder of frames into openpilot for lane visualization.")
  parser.add_argument("frame_dir", nargs="?", default="~/carla/out",
                      help="directory containing .png/.jpg frames")
  parser.add_argument("--fps", type=float, default=20.0, help="frame rate for injected stream")
  parser.add_argument("--loop", action="store_true", help="loop over frames forever")
  parser.add_argument("--no-ui", action="store_true", help="start modeld only")
  parser.add_argument("--device-type", default="mici", choices=["mici", "tici"],
                      help="device type used for camera intrinsics lookup")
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


def main() -> None:
  args = parse_args()
  frame_dir = Path(args.frame_dir).expanduser().resolve()
  frames = load_frames(frame_dir)

  # tinygrad expects numeric values for these knobs; clear incompatible shell overrides.
  for key in ("DEBUG", "IMAGE", "BEAM", "NOOPT"):
    if key in os.environ:
      try:
        int(os.environ[key])
      except ValueError:
        os.environ.pop(key, None)

  params = Params()
  cp = car.CarParams(notCar=True, wheelbase=1.0, steerRatio=10.0)
  cp.openpilotLongitudinalControl = False
  params.put("CarParams", cp.to_bytes())
  params.put("CarParamsPersistent", cp.to_bytes())

  procs = ["modeld"]
  if not args.no_ui:
    procs.append("ui")

  for name in procs:
    managed_processes[name].start()

  pm = messaging.PubMaster([
    "deviceState", "pandaStates", "liveCalibration", "carState", "carControl",
    "controlsState", "selfdriveState", "driverMonitoringState", "liveDelay",
    "roadCameraState", "wideRoadCameraState",
  ])

  vipc = VisionIpcServer("camerad")
  vipc.create_buffers(VisionStreamType.VISION_STREAM_ROAD, 20, FRAME_W, FRAME_H)
  vipc.create_buffers(VisionStreamType.VISION_STREAM_WIDE_ROAD, 20, FRAME_W, FRAME_H)
  vipc.start_listener()

  running = True

  def stop(_signum, _frame):
    nonlocal running
    running = False

  signal.signal(signal.SIGINT, stop)
  signal.signal(signal.SIGTERM, stop)

  frame_id = 0
  interval = 1.0 / args.fps

  try:
    while running:
      for frame_path in frames:
        if not running:
          break

        bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if bgr is None:
          continue
        bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        nv12 = bgr_to_nv12(bgr)

        timestamp_ns = int(frame_id * interval * 1e9)
        vipc.send(VisionStreamType.VISION_STREAM_ROAD, nv12, frame_id, timestamp_ns, timestamp_ns)
        vipc.send(VisionStreamType.VISION_STREAM_WIDE_ROAD, nv12, frame_id, timestamp_ns, timestamp_ns)
        publish_static_msgs(pm, args.device_type, frame_id)

        frame_id += 1
        time.sleep(interval)

      if not args.loop:
        break
  finally:
    for name in reversed(procs):
      managed_processes[name].stop()


if __name__ == "__main__":
  main()
