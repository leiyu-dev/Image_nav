"""Draw the report figures from the audited benchmark and recorded trajectories."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from go2_gs_image_nav.scripts.benchmark import ROOT, VARIANTS

OUT = ROOT / 'docs/final'
NAVY, BLUE, TEAL, RED, GOLD = '#172b42', '#2465b7', '#007764', '#c23943', '#d28a24'
GRAY, RULE = '#52667b', '#dce5eb'


@lru_cache(None)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc', size, index=2)


def label(draw, x, y, string, size=22, color=NAVY, bold=False, anchor='lm'):
    draw.text((x,y), string, fill=color, font=font(size, bold), anchor=anchor)


def page(title, note, height):
    image = Image.new('RGB', (1600,height), 'white')
    draw = ImageDraw.Draw(image)
    label(draw, 56, 55, title, 38, NAVY, True)
    label(draw, 56, 111, note, 23, GRAY)
    draw.line((56,150,1544,150), RULE, 2)
    return image, draw


def diagram():
    image, draw = page('01    从图像定位到停车确认', 'Go2   /   单张目标照片   +   在线 RGB-D   +   里程计   +   已建 3DGS 地图', 820)
    columns = [
        ('全局定位', BLUE, [('目标 RGB 与起点 RGB-D', '分别检索 72,576 个视图'),
                        ('鲁棒多尺度配准', '掩码、曝光补偿、候选分歧'),
                        ('启动消歧', '静态复核 → 安全转向 → 重检索')]),
        ('状态估计', TEAL, [('SE(2) 滤波', '用可信视觉锚点估计尺度和偏航'),
                        ('双假设验证', '新帧比较 A / B，连续两次胜出才切换'),
                        ('失跟恢复', '停车重定位 → 两帧确认 → 重规划')]),
        ('动作与到达', RED, [('局部动作排序', '成对训练策略 + 净空路线先验'),
                         ('扫掠足迹与制动', '多假设安全交集 → 前三动作重排'),
                         ('临停与末端精配准', '圈内确认完成，圈外恢复微调')])]
    for col, (name, color, items) in enumerate(columns):
        x = 56+col*512
        label(draw, x, 202, name, 30, color, True)
        for j, (heading, detail) in enumerate(items):
            y = 250+j*153
            draw.rectangle((x,y,x+464,y+115), '#f0f5f8')
            draw.rectangle((x,y,x+6,y+115), color)
            label(draw, x+23,y+34,heading,25,NAVY,True)
            label(draw, x+23,y+79,detail,22,GRAY)
            if j<2:
                label(draw, x+230,y+130,'↓',24,color,True,'mm')
        if col<2:
            label(draw, x+488,460,'→',30,GRAY,True,'mm')
    draw.line((56,704,1544,704),RULE,2)
    label(draw,56,755,'闭环反馈     执行速度指令后，下一帧观测重新进入滤波与复核。仿真真值只参与离线评分和显示。',24,TEAL,True)
    image.save(OUT/'system.png')


def trajectories(data):
    image, draw = page('02    同一路线上的真实轨迹与定位估计', '蓝色为真实机身，青色为估计，黑点为起点，红圈半径 0.22 m。每组使用相同比例尺。', 1060)
    for i, case in enumerate((5, 0)):
        pair = [data[v, case] for v in ('base','final')]
        points = np.array([p for d in pair for s in d['samples'] for p in (s['xy'],s['estimate']) if p] + [pair[0]['goal']])
        middle = (points.min(0)+points.max(0))/2
        scale = min(660/max(.1,np.ptp(points[:,0])),330/max(.1,np.ptp(points[:,1])))
        for col, record in enumerate(pair):
            r = record['result']
            x, y = 56+col*770, 175+440*i
            def xy(point):
                return tuple([x+355,y+235] + (point-middle)*[scale,-scale])
            label(draw,x,y+16,f"22101 / {case}    "+('最终版' if col else '原版')+
                  f"    终距 {r['actual_m']:.3f} m    {r['sim_s']:.1f} s",24,NAVY,True)
            draw.rectangle((x,y+55,x+710,y+415),'#f3f7fa')
            for key, color, width in [('xy',BLUE,6), ('estimate',TEAL,3)]:
                path = [xy(s[key]) for s in record['samples'] if s[key]]
                if len(path)>1:
                    draw.line(path,color,width)
            sx, sy = xy(record['samples'][0]['xy'])
            draw.ellipse((sx-6,sy-6,sx+6,sy+6),NAVY)
            gx,gy=xy(record['goal'])
            radius=.22*scale
            draw.ellipse((gx-radius,gy-radius,gx+radius,gy+radius),outline=RED,width=3)
            draw.line((x+16,y+399,x+16+scale,y+399),GRAY,3)
            label(draw,x+20+scale,y+395,'1 m',15,GRAY)
    image.save(OUT/'trajectories.png')


def timeline(record):
    samples = record['samples']
    result = record['result']
    image, draw = page('03    末端复核与里程计自标定', '22101 / 0    蓝线为实际距离或 A，青线为估计距离或 B。橙线标记切换，浅红区表示临停和精配准。', 956)
    end = result['sim_s']
    x = lambda t: 240+1260*t/end
    panels = [('到照片点 / m', [(BLUE, [s['distance'][1] for s in samples]),(TEAL,[s['image_m'] for s in samples])]),
              ('深度误差',[(c,[s['errors'][j] if s['errors'] else None for s in samples]) for j,c in enumerate([BLUE,TEAL])]),
              ('前向尺度',[(TEAL,[s['scale'] for s in samples])])]
    for i,(title, series) in enumerate(panels):
        top = 200+235*i
        values = [v for _,seq in series for v in seq if v is not None]
        low = 0. if i<2 else min(.98,min(values))
        high = max(values)*1.05
        y = lambda v: top+165*(high-v)/(high-low)
        label(draw,48,top+80,title,21,NAVY,True)
        for s in samples:
            if s['mode'] in ('HOLD','REFINE'):
                u=x(s['step']/30)
                draw.rectangle((u-252/end,top,u,top+165),'#fbe1e1')
        for v in np.linspace(low,high,3):
            draw.line((240,y(v),1500,y(v)),RULE,2)
            label(draw,224,y(v),f'{v:.3f}',17,GRAY,anchor='rm')
        for step, *_ in result['changes']:
            u=x((step-1)/30)
            draw.line((u,top,u,top+165),GOLD,3)
        if i==0:
            draw.line((240,y(.22),1500,y(.22)),RED,2)
        for color, seq in series:
            path = [(x(s['step']/30),y(v)) for s,v in zip(samples,seq) if v is not None]
            if len(path)>1:
                draw.line(path,color,4)
    for v in range(0,int(end)+1,4):
        label(draw,x(v),877,f'{v} s',20,GRAY,anchor='mm')
    label(draw,55,927,'深度曲线在两次复核之间沿用最近一次读数。距离红线表示成功阈值。横轴为仿真时间。',20,GRAY)
    image.save(OUT/'timeline.png')


def comparison():
    table = json.loads((OUT/'summary.json').read_text())
    rows = [json.loads(line) for line in (OUT/'results.jsonl').read_text().splitlines()]
    image, draw = page('04    配对消融与压力测试', '标准组为同一批 80 条路线。终距箱体表示四分位区间，中线为中位数，须线表示第 10 和 90 百分位。', 1020)
    for left, title in [(56,'版本'),(320,'成功率'),(680,'SPL'),(870,'接触率'),(1110,'终距 / m')]:
        label(draw,left,195,title,24,NAVY,True)
    for j, variant in enumerate(VARIANTS):
        m = table['all'][variant]
        color = TEAL if j==6 else BLUE
        y = 252+62*j
        label(draw,56,y,variant,23,color,True)
        for left, length, value in [(320,220,m['success']/m['n']),(870,115,m['contact']/m['n'])]:
            draw.rectangle((left,y-9,left+length,y+9),RULE)
            draw.rectangle((left,y-9,left+length*value,y+9),color if left==320 else RED)
            label(draw,left+length+12,y,f'{value:.1%}',21)
        label(draw,680,y,f"{m['spl']:.3f}",22)
        vals = [r['actual_m'] for r in rows if r['profile']=='standard' and r['variant']==variant]
        a,b,c,d,e = 1110+np.minimum(1.,np.percentile(vals,[10,25,50,75,90]))*410
        draw.line((a,y,e,y),color,2)
        draw.rectangle((b,y-13,d,y+13),fill='#d2ecec',outline=color,width=2)
        draw.line((c,y-14,c,y+14),NAVY,3)
    for v in (0,.25,.5,.75,1):
        label(draw,1110+v*410,670,f'{v:g}'+('+' if v==1 else ''),17,GRAY,anchor='mm')
    draw.line((56,707,1544,707),RULE,2)
    label(draw,56,754,'压力测试    成功次数 / 路线数',24,NAVY,True)
    for j, (name, title) in enumerate([('slip','增益 0.75'),('gain','增益 1.10'),('extended','8–12 m')]):
        m = table[name]
        label(draw,56,812+58*j,title,22)
        for i,v in enumerate(('base','final')):
            label(draw,270+205*i,812+58*j, f"{v}   {m[v]['success']}/{m[v]['n']}",22,TEAL if i else BLUE)
    label(draw,780,754,'串行延迟    P50 / P95 毫秒',24,NAVY,True)
    for j, key in enumerate(('begin','tick','review','recover')):
        _, p, q = table['latency']['final'][key]
        label(draw,780,810+49*j,('启动','控制步','双假设复核','全局重定位')[j],21)
        label(draw,1030,810+49*j, '无样本' if p is None else f'{p:.2f}   /   {q:.2f}',21,TEAL)
    image.save(OUT/'comparison.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path)
    parser.add_argument('--final',type=Path)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    diagram()
    data = {}
    for name, folder in [('base',args.base),('final',args.final)]:
        for case in (0,5):
            file = OUT/f'standard-{name}-22101-{case}-preset.json'
            if folder:
                copyfile(folder/file.name,file)
            data[name,case]=json.loads(file.read_text())
    trajectories(data)
    timeline(data['final',0])
    if (OUT/'summary.json').exists():
        comparison()
