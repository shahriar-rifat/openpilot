#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2

from openpilot.tools.sim.lib.camerad import rgb_to_nv12


FRAME_W = 1344
FRAME_H = 760


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Prepare raw NV12 frames for comma-device model replay.")
  parser.add_argument("frame_dir", help="directory containing source .png/.jpg frames")
  parser.add_argument("--output-dir", default="~/carla_nv12", help="directory for raw NV12 output")
  parser.add_argument("--fps", type=float, default=20.0, help="virtual frame rate used for timestamps")
  parser.add_argument("--width", type=int, default=FRAME_W, help="output frame width")
  parser.add_argument("--height", type=int, default=FRAME_H, help="output frame height")
  return parser.parse_args()


def load_frames(frame_dir: Path) -> list[Path]:
  exts = ("*.png", "*.jpg", "*.jpeg")
  frames = sorted(p for ext in exts for p in frame_dir.glob(ext))
  if not frames:
    raise FileNotFoundError(f"no image frames found in {frame_dir}")
  return frames


def main() -> None:
  args = parse_args()
  frame_dir = Path(args.frame_dir).expanduser().resolve()
  output_dir = Path(args.output_dir).expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  frames = load_frames(frame_dir)
  manifest_frames: list[dict[str, int | str]] = []
  interval_ns = int(1e9 / args.fps)

  for frame_id, frame_path in enumerate(frames):
    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
      raise RuntimeError(f"failed to read {frame_path}")

    bgr = cv2.resize(bgr, (args.width, args.height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    nv12 = rgb_to_nv12(rgb)

    nv12_name = f"frame_{frame_id:06d}.nv12"
    (output_dir / nv12_name).write_bytes(nv12)

    manifest_frames.append({
      "frame_id": frame_id,
      "source_name": frame_path.name,
      "source_path": str(frame_path),
      "nv12_name": nv12_name,
      "timestamp_ns": frame_id * interval_ns,
    })

  manifest = {
    "width": args.width,
    "height": args.height,
    "fps": args.fps,
    "format": "nv12",
    "frames": manifest_frames,
  }
  (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
