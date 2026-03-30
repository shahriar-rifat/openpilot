#!/usr/bin/env python3
import argparse
import signal
import time

from cereal import car, log, messaging
from openpilot.common.params import Params
from openpilot.system.hardware import HARDWARE
from openpilot.system.manager.helpers import write_onroad_params
from openpilot.system.manager.process_config import managed_processes


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Record comma camera data off-car.")
  parser.add_argument("--with-ui", action="store_true", help="also start the UI for a live preview")
  parser.add_argument("--record-front", action="store_true", default=True,
                      help="record the driver camera stream too (default: enabled)")
  parser.add_argument("--no-record-front", action="store_false", dest="record_front",
                      help="disable driver camera recording")
  parser.add_argument("--interval", type=float, default=0.1,
                      help="heartbeat publish interval in seconds")
  return parser


def main() -> None:
  args = build_parser().parse_args()

  params = Params()
  params.put_bool("DisableLogging", False)
  params.put_bool("RecordFront", args.record_front)
  write_onroad_params(True, params)

  # Give optional consumers a consistent CarParams blob even though we are not attached to a car.
  CP = car.CarParams(notCar=True, wheelbase=1.0, steerRatio=10.0)
  params.put("CarParams", CP.to_bytes())
  params.put("CarParamsPersistent", CP.to_bytes())

  procs = ["loggerd", "encoderd", "camerad"]
  if args.with_ui:
    procs.append("ui")

  for name in procs:
    managed_processes[name].start()

  pm = messaging.PubMaster(["deviceState", "pandaStates", "carParams"])
  device_type = HARDWARE.get_device_type()
  running = True

  def stop(_signum, _frame):
    nonlocal running
    running = False

  signal.signal(signal.SIGINT, stop)
  signal.signal(signal.SIGTERM, stop)

  try:
    while running:
      device_state = messaging.new_message("deviceState", valid=True)
      device_state.deviceState.started = True
      device_state.deviceState.deviceType = device_type
      pm.send("deviceState", device_state)

      panda_states = messaging.new_message("pandaStates", 1, valid=True)
      panda_states.pandaStates[0].ignitionLine = True
      panda_states.pandaStates[0].pandaType = log.PandaState.PandaType.uno
      pm.send("pandaStates", panda_states)

      car_params = messaging.new_message("carParams", valid=True)
      car_params.carParams.notCar = True
      car_params.carParams.openpilotLongitudinalControl = False
      car_params.carParams.wheelbase = 1.0
      car_params.carParams.steerRatio = 10.0
      pm.send("carParams", car_params)

      time.sleep(args.interval)
  finally:
    write_onroad_params(False, params)
    for name in reversed(procs):
      managed_processes[name].stop()


if __name__ == "__main__":
  main()
