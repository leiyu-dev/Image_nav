"""Record paired Go2 sensor streams from the same MuJoCo task."""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.scripts.benchmark import configure
from go2_gs_image_nav.scripts.final_figures import label, OUT, BLUE, TEAL, RED, NAVY, GRAY


def capture(variant, seed, case):
    session = Session(configure(variant, 'standard'), case, seed=seed, preset_goal=True)
    session.begin()
    frames = []
    while True:
        nav = session.navigator
        t = session.step_index * session.control_period
        if t >= 60 and session.status in ('running', 'braking'):
            session.finish('timeout', 'sim_time_limit')
        done = session.status not in ('running', 'braking')
        if done or session.step_index % session.sensor_interval == 0:
            distance = session.goal_distances[1]
            mode = getattr(nav.recovery, 'phase', None) or getattr(nav.review, 'state', 'TRACK')
            if done:
                mode = '成功到达' if session.status == 'reached' and distance <= nav.stopping_radius else '未成功'
            frames.append((session.frame.rgb, distance, mode, t, session.plant.contact))
        if done:
            print(variant, frames[-1][1:])
            return frames, session.goal_rgb
        session.tick()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=22101)
    parser.add_argument('--case', type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    base, goal = capture('base', args.seed, args.case)
    final, photo = capture('final', args.seed, args.case)
    np.testing.assert_array_equal(photo, goal)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f'go2-{args.seed}-{args.case}.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 5, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError('OpenCV MPEG-4 encoding unavailable')
    count = max(len(base),len(final)) + 10
    try:
        for index in range(count):
            page = Image.new('RGB',(1280,720),'white')
            draw = ImageDraw.Draw(page)
            label(draw,30,34,'Go2   /   长距离图像目标导航',29,NAVY,True)
            label(draw,30,78,f'MuJoCo   ·   3DGS 机载视角   ·   {args.seed} / {args.case}   ·   到达半径 0.22 m',20,GRAY)
            label(draw,1100,50,'目标照片',19,GRAY,anchor='rm')
            page.paste(Image.fromarray(goal).resize((112,84)), (1124,10))
            for i,(name,frames,color) in enumerate([('原版',base,BLUE),('最终版',final,TEAL)]):
                rgb,dist,state,t,contact = frames[min(index,len(frames)-1)]
                left = 28+625*i
                label(draw,left,130,name,27,color,True)
                label(draw,left+594,130,f'{t:.1f} s',24,GRAY,anchor='rm')
                page.paste(Image.fromarray(rgb).resize((596,447),Image.Resampling.BILINEAR),(left,160))
                label(draw,left,650,state,24,color if state!='未成功' else RED,True)
                label(draw,left+596,650,f'实际距离   {dist:.3f} m',24,NAVY,anchor='rm')
                label(draw,left,692,'发生过障碍接触' if contact else '无障碍接触',18,GRAY)
            writer.write(cv2.cvtColor(np.asarray(page),cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(path))
    decoded = 0
    while reader.read()[0]:
        decoded += 1
    reader.release()
    if decoded != count:
        raise RuntimeError(f'only decoded {decoded} of {count} frames')
    print(path, count, 'frames')


if __name__ == '__main__':
    main()
