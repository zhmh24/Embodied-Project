"""Side-by-side RGB observations and normalized outputs for offline review."""
from functools import lru_cache

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(None)
def font(size, bold=False):
    for family in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class Movie:
    def __init__(self, path, task, source):
        self.source = source
        self.task = task
        self.file = av.open(str(path), "w", options={"movflags":"+faststart"})
        self.stream = self.file.add_stream("libx264", rate=15)
        self.stream.width, self.stream.height = 1280, 720
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf":"18", "preset":"veryfast"}

    def add(self, images, tick, phase, action, final=None):
        page = Image.new("RGB",(1280,720),"#112333")
        pen = ImageDraw.Draw(page)
        mint,white,dim = "#70e9c2","#f4f8f9","#adc3cf"
        def txt(x,y,msg,size=20,color=white,bold=False):
            pen.text((x,y),msg,font=font(size,bold),fill=color,anchor="lt")
        txt(26,23,self.task.upper(),36,mint,True)
        txt(183,34,"SO-101   /   V2   /   NORMALIZED",19,white,True)
        txt(780,34,self.source,18,dim,True)
        txt(1154,32,f"{tick/30:4.1f} s",23)
        def view(key,x,y,w,h):
            im = Image.fromarray(images[key]).resize((w,h),Image.Resampling.BILINEAR)
            page.paste(im,(x,y))
            title = key.replace("_"," ").upper()
            pen.rectangle((x,y,x+int(pen.textlength(title,font=font(15,True)))+24,y+29),fill="#112333")
            txt(x+10,y+6,title,15,mint,True)
        view("front",26,79,744,558)
        if self.task in ("sort","swap"):
            view("left_wrist",793,79,336,252)
            view("right_wrist",793,342,336,252)
            for side,row,y in zip(("LEFT","RIGHT"),action,(96,359)):
                txt(1145,y,side,16,mint,True)
                for i,x in enumerate(row):
                    txt(1145,y+31+i*31,("G" if i==5 else f"J{i+1}")+f"  {x:5.1f}",16)
        else:
            view("wrist",790,79,464,348)
            txt(795,459,"JOINT TARGETS    /    J1 - J5",16,dim,True)
            txt(795,496,"   ".join(f"{x:.1f}" for x in action[0,:5]),22)
            txt(795,554,"GRIPPER TARGET",16,dim,True)
            txt(795,586,f"{action[0,5]:.1f} %",28,mint,True)
        txt(26,663,"STEP  "+str(tick),18,dim,True)
        txt(184,655,phase.replace("_"," ").upper(),28,white,True)
        if final is not None:
            label = ("SIM PASS" if final else "SIM FAIL") + "   /   FINAL HOLD"
            txt(859,660,label,21,mint if final else "#ff9a75",True)
        else:
            txt(859,662,"OFFLINE   /   NO ROBOT CONNECTED",17,dim,True)
        for _ in range(23 if final is not None else 1):
            for packet in self.stream.encode(av.VideoFrame.from_image(page)):
                self.file.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()



def montage(clips, path):
    """Concatenate locally generated 15 fps offline task clips in order."""
    from fractions import Fraction
    with av.open(str(path),"w",options={"movflags":"+faststart"}) as out:
        stream = out.add_stream("libx264",rate=15)
        stream.width,stream.height = 1280,720
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf":"17","preset":"veryfast"}
        count = 0
        for clip in clips:
            with av.open(str(clip)) as src:
                for frame in src.decode(video=0):
                    frame.pts,frame.time_base,frame.pict_type = count,Fraction(1,15),0
                    for packet in stream.encode(frame):
                        out.mux(packet)
                    count += 1
        for packet in stream.encode():
            out.mux(packet)
    return count
