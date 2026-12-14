"""Desktop controls, a scanned third-person view and navigation previews."""
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from ..goal import load_goal
from .scene_view import SceneView


def diagnostics(nav):
    review = nav.review
    if review is None:
        return ""
    mode = getattr(nav.recovery, "phase", None) or review.state
    label = {"TRACK": "普通跟踪", "HOLD": "临停", "REFINE": "RGB-D 精配准", "SHIELD": "护盾干预",
             "INIT_VERIFY": "启动复核", "INIT_TURN": "主动转向", "INIT_SETTLE": "等待停稳",
             "RECOVER_HOLD": "失跟制动", "RECOVER_VERIFY": "全局重定位"}.get(mode, "")
    if review.source is not None:
        label += f" 双假设复核 q={2-review.votes}"
    scores = "无" if not review.scores else " / ".join(f"{v:.3f}" for v in review.scores)
    e = review.events
    return (f"\n{mode} {label}    sᵥ={nav.tracker.scale:.3f}    最近 A/B 误差 {scores}"
            f"\n复核 {e['reviews']}    切换 {e['switch_accepted']+e['switch_rejected']}    临停 {e['holds']}"
            f"    恢复 {e['recover']}/{e['attempts']}    干预 {e['shield']}")


class Application:
    def __init__(self, root, session):
        self.root, self.session = root, session
        root.title("Go2 图像目标导航 · MuJoCo 实时仿真")
        self.scene_view = SceneView(session)
        self.show_ceiling = tk.BooleanVar(value=False)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.closed = False
        self.last_draw = 0.
        self.next_tick = time.monotonic()
        self.draw_pending = True
        self.drag = None
        self.images = {}
        self.preview_rgb = {}

        container = ttk.Frame(root, padding=10)
        container.pack()
        left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="n")
        ttk.Label(left, text="3DGS 扫描场景 · Go2 实时跟随视角").pack(anchor="w")
        self.world = ttk.Label(left)
        self.world.pack(pady=(5, 2))
        view_controls = ttk.Frame(left)
        view_controls.pack(fill="x")
        ttk.Label(view_controls, text="拖动旋转 · 滚轮缩放").pack(side="left")
        ttk.Checkbutton(view_controls, text="显示完整扫描（含天花板）", variable=self.show_ceiling,
                        command=self.refresh_view).pack(side="right")
        self.world.bind("<ButtonPress-1>", lambda event: setattr(self, "drag", (event.x, event.y)))
        self.world.bind("<B1-Motion>", self.rotate)
        self.world.bind("<Button-4>", lambda _: self.zoom(.9))
        self.world.bind("<Button-5>", lambda _: self.zoom(1.1))
        self.world.bind("<MouseWheel>", lambda event: self.zoom(.9 if event.delta > 0 else 1.1))

        panel = ttk.Frame(container, padding=(12, 0, 0, 0))
        panel.grid(row=0, column=1, sticky="n")
        ttk.Label(panel, text="通行网格 · +X 向右，+Y 向上").pack(anchor="w")
        grid = session.scene.map
        self.map_scale = min(458/grid.free.shape[0], 265/grid.free.shape[1])
        self.map_w, self.map_h = [round(n*self.map_scale) for n in grid.free.shape]
        self.map = tk.Canvas(panel, width=self.map_w, height=self.map_h, highlightthickness=0)
        self.map.pack(pady=6)
        self.map.bind("<Button-1>", self.pick)
        pixels = np.full((*grid.free.shape, 3), [35, 45, 55], np.uint8)
        pixels[grid.floor] = [113, 128, 140]
        pixels[grid.free] = [214, 225, 217]
        pixels[grid.obstacles] = [138, 87, 70]
        background = Image.fromarray(pixels.transpose(1, 0, 2)[::-1])
        self.map_image = ImageTk.PhotoImage(background.resize((self.map_w, self.map_h), Image.Resampling.NEAREST))
        self.map.create_image(0, 0, anchor="nw", image=self.map_image)
        ttk.Label(panel, text="浅色可选目标 · 棕色障碍 · 灰色地面支持 · 深色未确认").pack(anchor="w", pady=(0, 6))

        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(0, 8))
        for label, command in (("打开目标图", self.open_goal), ("开始 / 继续", self.start),
                               ("暂停", self.pause), ("重置起点", self.reset)):
            ttk.Button(buttons, text=label, command=command).pack(side="left", padx=(0, 4))
        previews = ttk.Frame(panel)
        previews.pack()
        self.previews = {}
        for column, (key, label) in enumerate((("goal", "目标照片"), ("rgb", "实时 RGB"),
                                                ("subgoal", "当前子目标"))):
            widget = ttk.Label(previews)
            widget.grid(row=1, column=column, padx=2)
            ttk.Label(previews, text=label).grid(row=0, column=column)
            self.previews[key] = widget
        self.status = tk.StringVar()
        self.metrics = tk.StringVar()
        self.notice = tk.StringVar()
        ttk.Label(panel, textvariable=self.status, wraplength=450).pack(anchor="w", pady=(12, 4))
        ttk.Label(panel, textvariable=self.metrics, wraplength=450).pack(anchor="w")
        ttk.Label(panel, textvariable=self.notice, wraplength=450, foreground="#933b26").pack(anchor="w", pady=(5, 0))
        ttk.Label(panel, text="蓝线为实际轨迹，橙线为规划路线，绿点为当前子目标。").pack(anchor="w", pady=(8, 0))
        if session.navigator.review:
            ttk.Label(panel, text="青色 A 主估计    品红 B 候选    黄色切换点    红圈到达范围").pack(anchor="w")
        root.bind("<space>", lambda _: self.pause() if session.status == "running" else self.start())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()
        root.after(10, self.tick)

    def world_to_pixel(self, xy):
        grid = self.session.scene.map
        x, y = (np.asarray(xy[:2])-grid.origin)/grid.config.resolution_m
        return x*self.map_w/grid.free.shape[0], self.map_h-y*self.map_h/grid.free.shape[1]

    def pick(self, event):
        if self.job is not None:
            return
        grid = self.session.scene.map
        xy = grid.origin + grid.config.resolution_m * np.array(
            [event.x*grid.free.shape[0]/self.map_w, (1-event.y/self.map_h)*grid.free.shape[1]])
        self.submit(self.session.select_point, xy)

    def open_goal(self):
        if self.job is not None:
            return
        path = filedialog.askopenfilename(title="选择目标照片", filetypes=[("图像", "*.png *.jpg *.jpeg")])
        if path:
            try:
                self.session.select_goal(*load_goal(path, fallback_fov=self.session.config["camera"]["horizontal_fov_deg"]))
                self.notice.set("")
                self.draw()
            except (OSError, ValueError) as error:
                self.notice.set(str(error))

    def submit(self, action, *args):
        if self.job is not None:
            return
        self.notice.set("")
        self.status.set("正在处理目标或准备仿真…")
        self.job = self.worker.submit(action, *args)

    def start(self):
        self.submit(self.session.begin)

    def pause(self):
        if self.job is None:
            self.session.stop()
            self.draw_pending = True

    def reset(self):
        self.submit(self.session.reset)

    def rotate(self, event):
        if self.drag is None:
            return
        x, y = self.drag
        camera = self.scene_view.camera
        camera.azimuth += .4*(event.x-x)
        camera.elevation = np.clip(camera.elevation-.4*(event.y-y), -85, 5)
        self.drag = (event.x, event.y)
        self.refresh_view()

    def zoom(self, factor):
        camera = self.scene_view.camera
        camera.distance = float(np.clip(camera.distance*factor, .8, 22.))
        self.refresh_view()

    def refresh_view(self):
        self.draw_pending = True

    def put_image(self, key, widget, rgb, size=None):
        image = Image.fromarray(rgb)
        if size:
            image.thumbnail(size, Image.Resampling.BILINEAR)
        self.images[key] = ImageTk.PhotoImage(image)
        widget.configure(image=self.images[key])

    def draw(self):
        s = self.session
        target = s.goal_marker if s.goal_marker is not None else getattr(s.navigator.goal, "image_position_xy", None)
        self.put_image("world", self.world, self.scene_view.render(show_ceiling=self.show_ceiling.get()))
        self.map.delete("live")
        def line(points, color):
            if points is not None and len(points) > 1:
                xy = [v for point in points for v in self.world_to_pixel(point)]
                self.map.create_line(*xy, fill=color, width=2, tags="live")
        def dot(point, color, radius):
            if point is None:
                return
            x, y = self.world_to_pixel(point)
            self.map.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline="", tags="live")
        line(s.navigator.route, "#e39c22")
        line(s.trace, "#2478e0")
        if target is not None:
            x, y = self.world_to_pixel(target)
            r = s.navigator.stopping_radius * self.map_scale / s.scene.map.config.resolution_m
            self.map.create_oval(x-r, y-r, x+r, y+r, dash=(3, 2), outline="#dc2626", width=2, tags="live")
        dot(target, "#e44b46", 3)
        if s.navigator.subgoal_rgb is not None:
            dot(s.navigator.guide.target, "#02a977", 4)
        dot(s.plant.xyyaw, "#2478e0", 6)
        review = s.navigator.review
        if review:
            for _, _, new in review.changes:
                dot(new, "#ffcf29", 3)
            main, other = s.navigator.tracker.x, review.shadow
            if main is not None and other is not None:
                self.map.create_line(*self.world_to_pixel(main), *self.world_to_pixel(other),
                                     fill="#ab1672", dash=(2, 2), tags="live")
            for state, color, length in ((other, "#dd1688", 26), (main, "#009da9", 17)):
                if state is not None:
                    x, y = self.world_to_pixel(state)
                    self.map.create_line(x, y, x+length*np.cos(state[2]), y-length*np.sin(state[2]),
                                         arrow=tk.LAST, width=3, fill=color, tags="live")
        for key, rgb in (("goal", s.goal_rgb), ("rgb", s.frame.rgb), ("subgoal", s.navigator.subgoal_rgb)):
            if key in self.preview_rgb and self.preview_rgb[key] is rgb:
                continue
            self.preview_rgb[key] = rgb
            if rgb is None:
                rgb = np.zeros((108, 144, 3), np.uint8)
            self.put_image(key, self.previews[key], rgb, (144, 108))
        ready = "请选择目标图或点击地图" if s.goal_rgb is None else "目标已选，点击开始"
        labels = dict(ready=ready, paused="已暂停", running="正在实时导航",
                      braking="到达目标附近，停车中", reached="到达目标附近并停车", failed="任务中止")
        estimated, actual = s.goal_distances
        status = labels[s.status]
        if s.status == "reached" and s.goal_marker is None:
            status = "控制器已停车，外部照片无拍摄点真值"
        elif s.status == "reached" and actual > s.navigator.stopping_radius:
            status = "定位认为已到达，实际位置偏离目标"
        issue = s.reason or s.visual_issue
        self.status.set(status + (f" · {issue}" if issue else ""))
        vx, wz = s.command
        metric = "实际" if s.goal_marker is not None else "到投影点"
        distances = "" if estimated is None else f"\n目标剩余　估计到投影点 {estimated:.2f} m / {metric} {actual:.2f} m"
        counts = s.visual_counts
        visual = f"\n视觉定位　接受 {counts['accepted']} / 未匹配 {counts['no_match']} / 拒绝 {counts['rejected']}"
        self.metrics.set(
            f"仿真 {s.step_index*s.control_period:.1f} s　速度指令 {vx:.2f} m/s / {wz:.2f} rad/s"
            + distances + visual + diagnostics(s.navigator))
        self.draw_pending = False

    def tick(self):
        if self.closed:
            return
        now = time.monotonic()
        if self.job is not None and self.job.done():
            try:
                self.job.result()
            except (ValueError, RuntimeError) as error:
                self.notice.set(str(error))
            self.job = None
            self.next_tick = now
            self.last_draw = 0.
            self.draw_pending = True
        if self.job is None:
            if now >= self.next_tick and self.session.status in ("running", "braking"):
                period = self.session.control_period
                # Catch up several control ticks after a slow draw. The physics
                # still integrates every tick, with a bounded amount of work
                # before returning to the Tk event loop.
                ticks = min(4, 1+int((now-self.next_tick)/period))
                try:
                    for _ in range(ticks):
                        self.session.tick()
                except (ValueError, RuntimeError) as error:
                    self.session.finish("failed", str(error))
                self.next_tick = max(self.next_tick + ticks*period, now)
                self.draw_pending = True
            if self.draw_pending and now-self.last_draw >= .10:
                self.draw()
                self.last_draw = now
        self.root.after(5, self.tick)

    def close(self):
        self.closed = True
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.session.stop()
        self.scene_view.close()
        self.root.destroy()


def run(session, *, autostart=False):
    root = tk.Tk()
    application = Application(root, session)
    if autostart:
        root.after(250, application.start)
    root.mainloop()
