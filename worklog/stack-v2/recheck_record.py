"""Diagnostic only. Same frame, nominal tape coordinates, no physical survey."""
import json
from pathlib import Path
import numpy as np

from fit_camera import estimate
from track1.front_checks import rectify_clicks, verify
from track1.real_front import profile


def main():
    data = json.loads(Path("worklog/sim2real/lift-recording-points.json").read_text())
    k = np.array(data["intrinsics"])
    marks = np.array(data["fit"])
    central = np.linalg.norm((marks[:,3:]-k[:2,2])/k[0,0],axis=1) < .425
    for label, dist in (("annotation",data["distortion"]), ("lift-profile",profile("lift")["front_dist"])):
        for points in (marks,marks[central]):
            print(label, len(points), "marks")
            try:
                table = np.c_[points[:,:2],rectify_clicks(points[:,3:], k, dist)]
                ex, residual = estimate(k,table)
                cfg = dict(front_K=k,front_dist=dist)
                errors = verify(dict(cfg,front_from_base=ex),dict(cfg,table_points=table),data["check"])
            except ValueError as exc:
                print("Rejected",exc)
                continue
            print("Worst fit px", max(residual), "held-out XY mm", errors)


if __name__ == "__main__":
    main()
