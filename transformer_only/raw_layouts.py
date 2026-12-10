"""Da un'estrazione completa (extract_landmarks.py --raw, 553 punti) ai layout usati dal loader.

  94  : layout storico (medie di gruppi del viso), stesso calcolo dell'estrazione standard
  127 : stile Google (phoenix_loader.POSE_127 / FACE_127), punti originali senza medie
  python -m transformer_only.raw_layouts 127 dataset/landmarks_raw_train dataset/landmarks_g127_train
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_landmarks as X  # noqa: E402

from transformer_only.data.phoenix_loader import FACE_127, POSE_127  # noqa: E402

HANDS = list(range(33, 75))   # mano sx + mano dx nel layout raw
FACE0 = 75                    # inizio della face mesh nel layout raw


def to_127(raw: np.ndarray) -> np.ndarray:
    return raw[:, POSE_127 + HANDS + [FACE0 + i for i in FACE_127]]


def to_94(raw: np.ndarray) -> np.ndarray:
    face = raw[:, FACE0:]
    groups = [(X._MOUTH_RAW_INDICES, X.MOUTH_LANDMARKS), (X._LEFT_EYE_RAW_INDICES, X.LEFT_EYE_LANDMARKS),
              (X._RIGHT_EYE_RAW_INDICES, X.RIGHT_EYE_LANDMARKS), ([X._NOSE_TIP_INDEX], 1),
              (X._LEFT_EYEBROW_RAW_INDICES, X.LEFT_EYEBROW_LANDMARKS),
              (X._RIGHT_EYEBROW_RAW_INDICES, X.RIGHT_EYEBROW_LANDMARKS)]
    out = np.zeros((len(raw), X.TOTAL_LANDMARKS, 4), dtype=np.float32)
    out[:, :17] = raw[:, :17]
    out[:, 17:59] = raw[:, HANDS]
    for t in np.flatnonzero(np.abs(face).sum((1, 2)) > 0):   # viso non rilevato → resta 0
        out[t, 59:] = [p for idx, n in groups for p in X._average_buckets(face[t, idx].tolist(), n)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", choices=["94", "127"])
    ap.add_argument("src_dir")
    ap.add_argument("dst_dir")
    a = ap.parse_args()
    conv = to_94 if a.layout == "94" else to_127
    dst = Path(a.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src_dir).glob("*.npy"))
    for f in files:
        np.save(dst / f.name, conv(np.load(f)))
    print(f"{len(files)} file → {dst}")
