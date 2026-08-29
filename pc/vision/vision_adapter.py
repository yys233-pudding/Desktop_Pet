"""PC-local Vision snapshot uploader.

Reads the atomically maintained ``latest_emotion.json`` file and uploads each
new sequence to the device-independent PC Server Vision endpoint.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import requests
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from comm.auth import get_secret_headers
from comm.vision_state import VisionSnapshotError, load_vision_snapshot


DEFAULT_SNAPSHOT_PATH = os.path.join(
    PROJECT_ROOT, "pc", "vision", "latest_emotion.json"
)


def upload_snapshot(snapshot: dict, server_base_url: str, timeout: float = 10.0):
    response = requests.post(
        f"{server_base_url.rstrip('/')}/vision/upload",
        json=snapshot,
        headers=get_secret_headers(),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def main():
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    parser = argparse.ArgumentParser(description="Upload the PC Vision snapshot to PC Server")
    parser.add_argument(
        "--input",
        default=os.getenv("VISION_JSON_PATH", DEFAULT_SNAPSHOT_PATH),
        help="Path to latest_emotion.json",
    )
    parser.add_argument(
        "--server",
        # Local adapter: same machine as pc/server.py, so localhost by default.
        # PC_BASE_URL in .env is the Pi-facing address (this machine's LAN IP)
        # and must not be reused here.
        default=os.getenv("PC_CLIENT_BASE_URL", "http://localhost:8001"),
        help="PC Server base URL",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.getenv("VISION_UPLOAD_INTERVAL_SECONDS", "1.0")),
        help="Polling interval in seconds (default: 1.0)",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("  PC Vision Adapter")
    print(f"  Snapshot: {os.path.abspath(args.input)}")
    print(f"  Endpoint: {args.server.rstrip('/')}/vision/upload")
    print(f"  Poll interval: {args.interval:g}s")
    print("=" * 55)

    last_snapshot_key = None
    last_wait_message_at = 0.0
    while True:
        try:
            snapshot = load_vision_snapshot(args.input, default_source="pc_camera")
            sequence = snapshot["sequence"]
            snapshot_key = (
                snapshot["source"], snapshot["captured_at"], sequence
            )
            if snapshot_key != last_snapshot_key:
                result = upload_snapshot(snapshot, args.server)
                last_snapshot_key = snapshot_key
                print(
                    "[Vision Adapter] sent "
                    f"seq={sequence} status={snapshot['detector_status']} "
                    f"face={snapshot['face_detected']} "
                    f"emotion={snapshot['dominant_emotion']} "
                    f"server={result.get('msg', 'ok')}"
                )
        except FileNotFoundError:
            now = time.time()
            if now - last_wait_message_at >= 5:
                print(f"[Vision Adapter] waiting for snapshot: {args.input}")
                last_wait_message_at = now
        except VisionSnapshotError as exc:
            print(f"[Vision Adapter] invalid snapshot: {exc}")
        except requests.RequestException as exc:
            print(f"[Vision Adapter] upload failed: {exc}")
        except KeyboardInterrupt:
            print("\n[Vision Adapter] stopped")
            break
        time.sleep(max(0.1, args.interval))


if __name__ == "__main__":
    main()
