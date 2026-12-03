from __future__ import annotations

import argparse
import sys
import csv
import urllib.request
import hashlib
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app.services.libras_features import sequence_to_vector, FRAMES_PER_SEQUENCE

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_hand_model(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Baixando modelo detector MediaPipe...")
        temp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, temp)
        temp.replace(path)


def create_landmarker(model_path: Path):
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
    )
    return vision.HandLandmarker.create_from_options(options)


def result_to_frame(result) -> dict:
    hands = []
    for i, points in enumerate(result.hand_landmarks or []):
        side = "Unknown"
        try:
            side = result.handedness[i][0].category_name
        except (IndexError, AttributeError, TypeError):
            pass
        hands.append({
            "handedness": side,
            "landmarks": [{"x": p.x, "y": p.y, "z": p.z} for p in points],
        })
    return {"hands": hands}


def locate_video(dataset_dir: Path, video_id: str, video_name: str | None) -> Path | None:
    names = []
    for raw in (video_id, video_name or ""):
        if raw:
            name = Path(raw).name
            names.append(name)
            if not Path(name).suffix:
                names.append(name + ".mp4")
    for name in names:
        for candidate in (dataset_dir / "videos" / name, dataset_dir / name):
            if candidate.exists():
                return candidate
    for name in names:
        candidate = next(dataset_dir.rglob(name), None)
        if candidate and candidate.is_file():
            return candidate
    return None


def extract_video(path: Path, landmarker) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Vídeo sem contagem de frames válida: {path}")

    indices = np.linspace(0, total - 1, FRAMES_PER_SEQUENCE).round().astype(int)
    frames = []

    for frame_index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, bgr = cap.read()
        if not ok:
            frames.append({"hands": []})
            continue
        if bgr.shape[1] > 960:
            bgr = cv2.resize(bgr, (960, round(bgr.shape[0] * 960 / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        frames.append(result_to_frame(result))

    cap.release()
    visible = [i for i, frame in enumerate(frames) if frame["hands"]]
    if len(visible) < 8:
        raise ValueError("Menos de 8 frames com mãos detectadas")
    return sequence_to_vector(frames[visible[0]:visible[-1]+1])


def extract_keyframes(path: Path, landmarker) -> np.ndarray:
    """Sample independently decodable H.264 frames on a uniform 10 Hz timeline."""
    width, height = 768, 432
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-skip_frame", "nokey", "-skip_loop_filter", "all",
            "-threads", "1", "-i", str(path), "-an",
            "-vf", f"fps=10,scale={width}:{height}", "-filter_threads", "1",
            "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        timeout=60,
    )
    frames = []
    previous = None
    frame = None
    visible_keyframes = 0
    for rgb in np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3):
        if previous is None or not np.array_equal(rgb, previous):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame = result_to_frame(landmarker.detect(image))
            visible_keyframes += bool(frame["hands"])
            previous = rgb
        frames.append(frame)
    visible = [i for i, frame in enumerate(frames) if frame["hands"]]
    if visible_keyframes < 3 or len(visible) < 8:
        raise ValueError("Poucos quadros-chave com mãos detectadas")
    return sequence_to_vector(frames[visible[0]:visible[-1] + 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/minds-libras")
    parser.add_argument("--output", default="datasets/minds-libras/features.npz")
    parser.add_argument("--limit", type=int, default=0, help="0 = todos; útil para teste inicial")
    parser.add_argument("--keyframes", action="store_true", help="Acelera a extração de vídeos MINDS-Libras com FFmpeg.")
    args = parser.parse_args()
    extractor = extract_keyframes if args.keyframes else extract_video
    cache_version = "v1-keyframes768" if args.keyframes else "v1-resize960"

    dataset_dir = Path(args.dataset)
    csv_path = dataset_dir / "annotations.csv"
    if not csv_path.exists():
        # Nomes oficiais: 01AcontecerSinalizador01-1.mp4
        import re
        candidates = sorted(dataset_dir.rglob("*.mp4"))
        rows = []
        for path in candidates:
            match = re.fullmatch(r"\d+(.+?)Sinalizador(\d+)-(\d+)\.mp4", path.name, re.I)
            if match:
                rows.append({"class": match[1], "user_id": match[2], "video_id": path.name})
        if not rows:
            raise SystemExit(f"Nenhum vídeo MINDS-Libras encontrado em {dataset_dir}. Coloque os vídeos e, se disponível, annotations.csv nessa pasta.")
    else:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or not {"class", "video_id", "user_id"}.issubset(rows[0]):
            raise SystemExit("CSV incompatível: esperado class, video_id e user_id.")

    model_path = Path("models/hand_landmarker.task")
    ensure_hand_model(model_path)

    cache = dataset_dir / "feature-cache"
    cache.mkdir(exist_ok=True)
    X, y, groups, paths = [], [], [], []
    # Filter downloaded files before applying the limit.
    rows = [r for r in rows if locate_video(dataset_dir, str(r.get("video_id", "")), str(r.get("video_name", "")))]
    if args.limit:
        rows = rows[:args.limit]

    with create_landmarker(model_path) as landmarker:
        for i, row in enumerate(rows, 1):
            label = str(row.get("class", "")).strip()
            video_id = str(row.get("video_id", "")).strip()
            video_name = str(row.get("video_name", "")).strip()
            signer = str(row.get("user_id", "unknown")).strip() or "unknown"
            video_path = locate_video(dataset_dir, video_id, video_name)

            if not label or not video_path:
                print(f"[PULADO] linha {i}: vídeo/label ausente ({video_id})")
                continue

            try:
                stat = video_path.stat()
                key = hashlib.sha256(f"{cache_version}:{video_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
                cached = cache / (key + ".npy")
                if cached.exists():
                    feature = np.load(cached, allow_pickle=False)
                else:
                    feature = extractor(video_path, landmarker)
                    np.save(cached, feature, allow_pickle=False)
                X.append(feature)
                y.append(label)
                groups.append(signer)
                paths.append(str(video_path))
                print(f"[{i}/{len(rows)}] OK: {label} / {signer}")
            except Exception as exc:
                print(f"[ERRO] {video_path}: {exc}")

    if not X:
        raise SystemExit("Nenhum vídeo processado. Confira annotations.csv e a pasta videos.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=np.stack(X),
        y=np.array(y),
        groups=np.array(groups),
        paths=np.array(paths),
    )
    print(f"\nSalvo: {out}")
    print(f"Amostras processadas: {len(X)}")
    print(f"Classes: {len(set(y))}")
    print(f"Sinalizadores: {len(set(groups))}")


if __name__ == "__main__":
    main()
