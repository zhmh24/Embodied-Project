"""Check the initial Stack fallback against known projections and adjacent frames."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.stack_v2 import ConsoleLocator, Rectifier
from track1.real_front import profile, silhouette_pose

cfg = profile("stack")
loc = ConsoleLocator(cfg["rectified_K"],cfg["front_from_base"])
remap = Rectifier(np.array(cfg["front_K"]),cfg["front_dist"],cfg["rectified_K"])
errors = []
for x in (.18,.23,.28):
    for y in (-.05,0,.05):
        for yaw in np.linspace(-.7,.7,7):
            corners = Rotation.from_euler("z",yaw).apply(loc.corners)
            uv = loc._project(corners+[x,y,0],loc.intrinsics,loc.world_to_camera)
            image = Image.new("RGB",(640,480),"white")
            draw = ImageDraw.Draw(image)
            draw.polygon([tuple(v) for v in uv[ConvexHull(uv).vertices]],(190,42,47))
            draw.text(tuple(uv.mean(0)-5),"B",fill="white")
            rgb = np.asarray(image)
            seed = loc.locate(rgb,max_residual_px=10)
            result = silhouette_pose(loc,rgb,seed)
            assert result is not None
            errors.append(np.linalg.norm(result[0]-[x,y])*1000)
assert max(errors)<2
print("synthetic",len(errors),"median/max mm",np.median(errors),max(errors))
for color in ("white","red"):
    assert silhouette_pose(loc,np.asarray(Image.new("RGB",(640,480),color)),np.array([.2,0])) is None

if len(sys.argv)>1:
    import av
    import pyarrow.parquet as pq
    d = Path(sys.argv[1])/"stack"
    for row in pq.read_table(d/"meta/episodes").to_pylist():
        idx = row["episode_index"]
        if idx not in (3,22,31,44,46,49,70,87,92,94):
            continue
        prefix = "videos/observation.images.front"
        chunk,file,time = [row[prefix+"/"+k] for k in ("chunk_index","file_index","from_timestamp")]
        poses = []
        with av.open(str(d/prefix/f"chunk-{chunk:03d}/file-{file:03d}.mp4")) as video:
            stream = video.streams.video[0]
            video.seek(int(time/stream.time_base),stream=stream)
            for f in video.decode(stream):
                if f.time < time-.01:
                    continue
                if f.time >= time+.15:
                    break
                rgb = remap(f.to_ndarray(format="rgb24"))
                seed = loc.locate(rgb,max_residual_px=10)
                result = silhouette_pose(loc,rgb,seed) if seed is not None else None
                if result is not None:
                    poses.append(result[0])
        print(idx,len(poses),"XY span mm",np.ptp(poses,axis=0)*1000 if poses else None)
