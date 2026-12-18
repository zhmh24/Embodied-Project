"""Offline inputs for replay. No active station state is loaded."""
from pathlib import Path
import os,json,collections
import numpy as np
base=Path(__file__).resolve().parent
repo=base.parents[1]
results=Path(os.environ.get('LS_OUT',repo/'runs/ls_replay')).resolve()
console=Path(os.environ['TRACK1_V2_CONSOLE']).resolve()
def read(f):return json.loads(f.read_bytes())
def scale(span):return np.r_[np.array(span[:5])*360/4095/200,1.]
def save(p,x):p.write_text(json.dumps(x,indent=1,ensure_ascii=False,default=lambda z:np.array(z).tolist(),allow_nan=False),encoding='utf8')
