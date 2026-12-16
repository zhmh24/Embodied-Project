"""Cache one RGB image per episode, indexed by the released video timestamps."""
from pathlib import Path
import sys
import av
import pyarrow.parquet as pq

for task in ("lift","stack","sort"):
    root = Path(sys.argv[1])/task
    prefix = "videos/observation.images.front"
    out = Path("runs/front-real")/task
    out.mkdir(parents=True, exist_ok=True)
    for row in pq.read_table(root/"meta/episodes").to_pylist():
        chunk, file, time = [row[prefix+"/"+k] for k in ("chunk_index","file_index","from_timestamp")]
        path = root/prefix/f"chunk-{chunk:03d}/file-{file:03d}.mp4"
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            video.seek(int(time/stream.time_base), stream=stream)
            frame = next(f for f in video.decode(stream) if f.time >= time-.01)
            assert abs(frame.time-time)<.011
            frame.to_image().save(out/f"{row['episode_index']:03d}.png")
    print(task,len(list(out.glob("*.png"))))
