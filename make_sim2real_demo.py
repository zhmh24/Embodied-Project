"""Render the local Dec 15 results for presentation. No device access."""
from pathlib import Path
from functools import lru_cache
import json
import av
from PIL import Image,ImageDraw,ImageFont

R = Path(__file__).resolve().parent/'runs'
dest = R/'my-sim2real'
dest.mkdir(exist_ok=True)
target=dest/'SO101-Sim2Real.mp4'
if target.exists():
    raise SystemExit(f'Already rendered: {target}')
mint='#72efc6'
white='#f2f7fb'
dim='#abcdde'
orange='#ffae87'
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('msyhbd.ttc' if bold else 'msyh.ttc',size)
def label(im,x,y,s,n=24,color=white,bold=False,anchor='lm'):
    d=ImageDraw.Draw(im)
    f=font(n,bold)
    box=d.textbbox((x,y),s,font=f,anchor=anchor)
    assert box[0]>=0 and box[2]<=1280,s
    d.text((x,y),s,font=f,fill=color,anchor=anchor)
def page(section,title,caption):
    im=Image.new('RGB',(1280,720),'#091824')
    label(im,36,35,section,22,mint,True)
    label(im,222,35,title,26,white,True)
    label(im,1244,35,'SO-101   /   SIM2REAL',19,dim,True,'rm')
    label(im,640,674,caption,25,white,False,'mm')
    return im
def frames(path):
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            yield f.to_image()
def metric(folder):
    return json.loads((R/folder/'result.json').read_text())
with av.open(str(dest/'render.mp4'),'w',options={'movflags':'+faststart'}) as out:
    stream=out.add_stream('libx264',rate=15)
    codec=stream.codec_context
    codec.width,codec.height=1280,720
    codec.pix_fmt='yuv420p'
    codec.options={'crf':'17','preset':'veryfast'}
    def add(im,count=1):
        for _ in range(count):
            for packet in stream.encode(av.VideoFrame.from_image(im)):
                out.mux(packet)
    im=page('TRACK 1','部署与评测','本次展示使用物理仿真和实拍录像，尚未进行真机自主测试。')
    label(im,70,190,'从单任务接入到三任务部署',58,white,True)
    label(im,74,279,'Lift    /    Stack    /    Sort',35,mint,True)
    label(im,74,405,'团队已有',26,dim,True)
    label(im,270,405,'三项视觉策略、Stack V2 接口与腕部校正',30)
    label(im,74,487,'本次新增',26,mint,True)
    label(im,270,487,'统一归一化接口、标定检查、闭环评测与三任务记录',30)
    add(im,75)
    for task,title,caption in [
        ('lift','Lift   ·   右臂抓取','前视图定位红块，逆运动学求解关节目标。方块底部需离桌至少 5 cm。'),
        ('stack','Stack   ·   红块叠到绿块上','复用团队的腕部视觉与夹爪反馈，松手后检查位置和稳定性。'),
        ('sort','Sort   ·   双臂分拣','右臂先搬红块，左臂再搬绿块。每次输出 12 个目标值，左臂在前。')]:
        folder=f'v2-last-check/simulation/{task}/162'
        assert metric(folder)['success']
        im=page('01    仿真闭环',title+'     /     起点 162',caption)
        for f in frames(R/folder/'demo.mp4'):
            im.paste(f.resize((1008,567)),(136,68))
            add(im)
    a,b='v2-offset/stack/150','v2-corrected/stack/150'
    assert not metric(a)['success'] and metric(b)['success']
    im=page('02    误差实验','Stack   ·   前视外参沿桌面 x 方向偏移 5 mm','两侧使用相同起点 150。左侧提前撤回后保留末帧，右侧继续执行。')
    for x,s,color in [(24,'关闭腕部校正',orange),(652,'开启团队的腕部校正',mint)]:
        label(im,x,105,s,27,color,True)
    left=frames(R/a/'demo.mp4')
    lf=None
    for i,rf in enumerate(frames(R/b/'demo.mp4')):
        lf=next(left,lf)
        for x,f in [(24,lf),(652,rf)]:
            im.paste(f.crop((26,79,770,637)).resize((604,453)),(x,137))
        layer=im.copy()
        if i>=42:label(layer,24,619,'本轮撤回    /    五个起点成功 0 次',23,orange,True)
        if i>=223:label(layer,652,619,'本轮完成    /    五个起点成功 5 次',23,mint,True)
        add(layer,38 if i==245 else 1)
    ep=next((R/'v2-practice-checked').glob('episode_*/result.json'))
    result=json.loads(ep.read_text())
    assert result['domain']=='simulation' and result['frames']==1141 and not result['dropped']
    im=page('03    虚拟演练','助教实拍录像   /   虚拟关节   /   约 6 倍速','画面来自已有录像，不随策略动作变化。本段仅验证控制台与记录流程。')
    for x,s in [(24,'前置相机'),(652,'右腕相机')]:
        label(im,x,101,s,25,mint,True)
    label(im,640,618,'45 秒演练     /     1,141 条虚拟指令     /     双路录像各 1,141 帧     /     丢帧 0',23,white,True,'mm')
    with av.open(str(ep.parent/'front.mp4')) as front,av.open(str(ep.parent/'wrist.mp4')) as wrist:
        t=0
        for l,r in zip(front.decode(video=0),wrist.decode(video=0),strict=True):
            if l.time<t:continue
            t+=.4
            for x,f in [(24,l),(652,r)]:
                im.paste(f.to_image().resize((604,453)),(x,130))
            add(im)
    im=page('04    结果','仿真起点 150–154   /   每项 5 次','下一步在现场标定相机与关节，独立统计三项真机成功率。')
    label(im,75,154,'标准仿真标定下的末态成功次数',39,white,True)
    for x,task in zip([75,475,875],['Lift','Stack','Sort']):
        assert all(metric(f'v2-main/{task.lower()}/{s}')['success'] for s in range(150,155))
        label(im,x,284,task,32,dim,True)
        label(im,x,372,'5 / 5',66,mint,True)
    label(im,75,510,'前视偏移 5 mm 时，Stack 开启腕部校正后由 0/5 恢复至 5/5。',28)
    label(im,75,571,'仅测试一个方向的小样本扰动。真机尝试次数为 0。',24,dim)
    add(im,90)
    for packet in stream.encode():out.mux(packet)
(dest/'render.mp4').rename(target)
print(target)
