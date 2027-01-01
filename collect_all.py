"""Collect many signs one after another without retyping commands.

Default: the 24 static ASL alphabet letters (J and Z need movement, so they
are left out for now).

    python collect_all.py --camera "http://192.168.1.5:8080/video"
    python collect_all.py --labels A B C L Y --samples 200 --camera 0
    python collect_all.py --labels Hello Thank_You Yes No Help --camera 0

For every sign a camera window opens: make the sign, press SPACE to record,
and the next sign starts automatically when enough samples are collected.
Press N to move to the next sign, or Q/ESC to stop everything.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

STATIC_ASL_LETTERS = [
    letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if letter not in ("J", "Z")
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect signs one after another")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=STATIC_ASL_LETTERS,
        help="Signs to collect (default: 24 static ASL letters)",
    )
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--camera", default="0", help="Webcam index or IP-webcam URL")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    script = Path(__file__).with_name("collect_data.py")
    total = len(args.labels)
    for index, label in enumerate(args.labels, start=1):
        print(f"\n=== Sign {index}/{total}: {label} ===")
        print("Window par click karke sign banao, SPACE dabao. N = agla sign, Q = poora band.")
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--label",
                label,
                "--samples",
                str(args.samples),
                "--camera",
                args.camera,
                "--data-dir",
                args.data_dir,
            ]
        )
        if result.returncode == 2:
            print("\nBand kar diya. Jo data collect hua tha woh save hai.")
            return
        if result.returncode not in (0, 3):
            print(f"{label} collect nahi hua, agle sign par ja raha hoon.")

    print("\nSaare signs ho gaye. Ab model train karo:")
    print("    python train.py")


if __name__ == "__main__":
    main()
