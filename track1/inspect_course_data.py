"""Audit the supplied LeRobot v3 datasets without modifying the originals."""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


TASKS = ("lift", "stack", "sort")
FRAME_KEYS = ("episode_index", "frame_index", "index", "timestamp", "task_index",
              "observation.state", "action")


def sample_camera(task_root, info, key, episode, out):
    prefix = f"videos/{key}"
    file = task_root / info["video_path"].format(
        video_key=key,
        chunk_index=episode[f"{prefix}/chunk_index"],
        file_index=episode[f"{prefix}/file_index"],
    )
    start = episode[f"{prefix}/from_timestamp"]
    last = episode[f"{prefix}/to_timestamp"] - 1 / info["fps"]
    samples = {"start": start, "end": last}
    timestamps = {}
    with av.open(str(file)) as container:
        stream = container.streams.video[0]
        if float(stream.average_rate) != info["fps"]:
            raise ValueError(f"Video cadence disagrees with metadata: {file}")
        for frame in container.decode(stream):
            for label, time in samples.items():
                if label not in timestamps and abs(frame.time - time) < 0.001:
                    rgb = frame.to_ndarray(format="rgb24")
                    if list(rgb.shape) != info["features"][key]["shape"]:
                        raise ValueError(f"Video shape disagrees with metadata: {file}")
                    Image.fromarray(rgb).save(out / f"{key.rsplit('.', 1)[-1]}_{label}.png")
                    timestamps[label] = frame.time
            if len(timestamps) == len(samples):
                break
    if len(timestamps) != len(samples):
        raise ValueError(f"Unable to align sample frames in {file}")
    return {"file": file.relative_to(task_root).as_posix(), "timestamp_s": timestamps}


def inspect_task(task_root, out):
    info = json.loads((task_root / "meta/info.json").read_text(encoding="utf-8"))
    features = info["features"]
    cameras = [name for name, feature in features.items() if feature["dtype"] == "video"]
    episode_keys = [
        "episode_index", "length", "dataset_from_index", "dataset_to_index",
        "data/chunk_index", "data/file_index",
        *(f"videos/{camera}/{suffix}" for camera in cameras
          for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")),
    ]
    episodes = sorted(
        (row for path in (task_root / "meta/episodes").glob("*/*.parquet")
         for row in pq.read_table(path, columns=episode_keys).to_pylist()),
        key=lambda item: item["episode_index"],
    )
    shards = sorted((task_root / "data").glob("*/*.parquet"))
    tables = {file.relative_to(task_root).as_posix(): pq.read_table(file, columns=list(FRAME_KEYS))
              for file in shards}
    totals = [len(episodes), sum(table.num_rows for table in tables.values())]
    expected = [info["total_episodes"], info["total_frames"]]
    if totals != expected or sum(episode["length"] for episode in episodes) != expected[1]:
        raise ValueError(f"Metadata count mismatch in {task_root}")

    expected_start = 0
    max_time_error = 0.0
    for episode in episodes:
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        length = episode["length"]
        file = info["data_path"].format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"],
        )
        table = tables[file]
        local = start - int(table["index"][0].as_py())
        rows = table.slice(local, length)
        indices = np.arange(length)
        if (start != expected_start or end - start != length
                or not np.array_equal(rows["index"].to_numpy(), start + indices)
                or not np.array_equal(rows["frame_index"].to_numpy(), indices)
                or not np.all(rows["episode_index"].to_numpy() == episode["episode_index"])):
            raise ValueError(f"Episode boundary mismatch in {task_root} at index {start}")
        time_error = np.max(np.abs(rows["timestamp"].to_numpy() - indices / info["fps"]))
        max_time_error = max(max_time_error, float(time_error))
        expected_start = end

    feature_ranges = {}
    for key in ("observation.state", "action"):
        data = np.concatenate([np.asarray(table[key].to_pylist(), dtype=np.float32)
                               for table in tables.values()])
        if data.shape != (expected[1], *features[key]["shape"]) or not np.all(np.isfinite(data)):
            raise ValueError(f"Invalid {key} in {task_root}")
        feature_ranges[key] = {
            "names": features[key]["names"],
            "shape": features[key]["shape"],
            "min": data.min(axis=0).tolist(),
            "max": data.max(axis=0).tolist(),
        }

    out.mkdir()
    sample = episodes[0]
    decoded = {key: sample_camera(task_root, info, key, sample, out) for key in cameras}
    return {
        "format": info["codebase_version"],
        "episodes": totals[0],
        "frames": totals[1],
        "fps": info["fps"],
        "release_splits": info["splits"],
        "tasks": pq.read_table(task_root / "meta/tasks.parquet").to_pylist(),
        "max_frame_timestamp_error_s": max_time_error,
        "features": feature_ranges,
        "sample_episode": sample["episode_index"],
        "sampled_video_frames": decoded,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/eai"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    archive_sha256 = None
    if args.archive:
        with args.archive.open("rb") as archive:
            archive_sha256 = hashlib.file_digest(archive, "sha256").hexdigest()
    report = {
        "archive_sha256": archive_sha256,
        "tasks": {task: inspect_task(args.root / task, args.out / task) for task in TASKS},
    }
    (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for task, record in report["tasks"].items():
        print(f"{task}: {record['episodes']} episodes, {record['frames']} frames")
    print(f"Audit and sample frames: {args.out}")


if __name__ == "__main__":
    main()
