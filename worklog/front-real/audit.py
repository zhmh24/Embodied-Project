from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from track1.real_front import identify,profile
from track1.stack_v2 import Rectifier
from track1.real_front import TableLocator
from track1.stack_v2 import ConsoleLocator

root = Path("runs/front-real")
cameras = {}
for key in ("lift","stack","sort","sort_late"):
    c = profile(key)
    cameras[key] = (Rectifier(np.array(c["front_K"]),c["front_dist"],c["rectified_K"]),
                    (TableLocator if key.startswith("sort") else ConsoleLocator)(c["rectified_K"],c["front_from_base"]))
for task in ("lift","stack","sort"):
    counts = Counter()
    for i,path in enumerate(sorted((root/task).glob("*.png"))):
        frame = np.array(Image.open(path))
        try:
            name = identify(frame,task)
        except ValueError as e:
            counts["reject"]+=1
            if counts["reject"]==1:print(task,e)
            continue
        counts[name]+=1
        rectify,loc = cameras[name]
        rgb = rectify(frame)
        if i in (0,50):Image.fromarray(rgb).save(root/f"{task}{i}.png")
        ok = True
        for color in (["red"] if task=="lift" else ["red","green"]):
            xy = loc.locate(rgb,color,allow_hidden_top=task=="lift",max_residual_px=10 if task=="stack" else 4)
            lo,hi = (.101,.257) if task=="sort" else (-.083,.083)
            if xy is None or not (.15<=xy[0]<=.314 and lo<=xy[1]<=hi):
                print(i,color,xy,loc._bounds(rgb,color))
                counts["miss_"+color]+=1
                ok=False
        counts["all"]+=int(ok)
    print(task,counts,flush=True)
