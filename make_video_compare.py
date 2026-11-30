"""Side-by-side comparison video: H0 / H1 / H2 close-ups play at the same time.

Same standing error, part error and body sway as make_video.py. Ends with a
summary card (max and mean seam deviation per condition).
Usage:  python make_video_compare.py [--sway 2.0] [--out results/demo_compare.mp4]
"""
import argparse
import os
import subprocess

import numpy as np
import mujoco
from PIL import Image, ImageDraw

from sim_core import Params, WeldModel, run_trial, yaw_quat
from make_video import XML, HERE, FPS, PLAYBACK, TOL, find_font, ffmpeg_exe, demo_trial, add_sphere

PANELS = [("H0", "① 보정 없음", "도면 좌표 그대로 용접"),
          ("H1", "② 출발 전 터치 보정", "현재 기술 수준"),
          ("H2", "③ 터치 보정 + 실시간 보상", "개발 과제")]
PW, PH = 636, 600            # one panel (3 panels + gaps = 1920 px)
HEAD, LAB, FOOT = 96, 88, 44  # title bar, per-panel label, footer
GAP = 6
TW = 3 * PW + 2 * GAP
TH = HEAD + LAB + PH + FOOT
BG, BG2 = (17, 24, 39), (30, 41, 59)
GREEN, RED, WHITE, GREY = (134, 239, 172), (252, 165, 165), (255, 255, 255), (148, 163, 184)


def centered(dr, cx, y, text, font, fill):
    w = dr.textlength(text, font=font)
    dr.text((cx - w / 2, y), text, font=font, fill=fill)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sway", type=float, default=2.0, help="body sway peak (mm)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fovy", type=float, default=44.0, help="close camera vertical FOV for the panels")
    ap.add_argument("--summary-sec", type=float, default=5.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "demo_compare.mp4"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    wm = WeldModel(XML, Params())
    m = wm.m
    d = mujoco.MjData(m)
    trial = demo_trial(wm, np.random.default_rng(a.seed))
    part_mocap = m.body("part").mocapid[0]
    cam = m.camera("close").id
    m.cam_fovy[cam] = a.fovy          # panels are narrower than 16:9, widen the view a little
    renderer = mujoco.Renderer(m, PH, PW)
    f_title, f_sub = find_font(38), find_font(22)
    f_lab, f_lab2, f_val = find_font(30), find_font(20), find_font(26)
    f_big, f_num = find_font(34), find_font(40)

    runs = [run_trial(wm, trial, cond, a.sway / 1000, np.random.default_rng(a.seed),
                      dt=PLAYBACK / FPS, record=True) for cond, _, _ in PANELS]
    n = max(len(r["q"]) for r in runs)

    proc = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{TW}x{TH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast", a.out],
                            stdin=subprocess.PIPE)

    title = "휴머노이드 필렛 용접 — 보정 방식별 토치 경로 비교"
    sub = (f"같은 조건 동시 재생 · 서는 위치 오차 30 mm·2°  부재 오차 5 mm·1°  몸통 흔들림 {a.sway:g} mm(+회전)")
    foot = "초록 = 용접선 이탈 ≤ 1 mm (허용)   빨강 = 1 mm 초과   ·   실제 속도의 4배"

    def render_panel(r, i):
        nr = len(r["q"])
        j = min(max(i, 0), nr - 1)
        c = wm.seam_mid
        d.mocap_pos[part_mocap] = c - r["part_R"] @ c + trial.part_shift
        d.mocap_quat[part_mocap] = yaw_quat(trial.part_yaw)
        b = r["base"][j]
        d.qpos[:] = wm.q_stand
        d.qpos[0:3], d.qpos[3:7] = b.pos, b.quat()
        d.qpos[wm.qadr] = r["q"][j]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        renderer.update_scene(d, camera=cam)
        if i >= 0:
            for k in range(j + 1):
                ok = r["devs"][k] <= TOL
                add_sphere(renderer.scene, r["tip"][k], 0.0009, (0.1, 0.9, 0.3, 1) if ok else (1, 0.15, 0.1, 1))
        cur = r["devs"][j] * 1000 if i >= 0 else 0.0
        mx = r["devs"][: j + 1].max() * 1000 if i >= 0 else 0.0
        return renderer.render(), cur, mx

    for i in range(-int(1.5 * FPS), n + int(1.5 * FPS)):
        img = Image.new("RGB", (TW, TH), BG)
        dr = ImageDraw.Draw(img)
        dr.text((28, 10), title, font=f_title, fill=WHITE)
        dr.text((30, 60), sub, font=f_sub, fill=(203, 213, 225))
        for p, ((cond, lab, lab2), r) in enumerate(zip(PANELS, runs)):
            x0 = p * (PW + GAP)
            frame, cur, mx = render_panel(r, i)
            dr.rectangle([x0, HEAD, x0 + PW - 1, HEAD + LAB - 1], fill=BG2)
            dr.text((x0 + 18, HEAD + 8), lab, font=f_lab, fill=WHITE)
            dr.text((x0 + 20, HEAD + 50), lab2, font=f_lab2, fill=GREY)
            img.paste(Image.fromarray(frame), (x0, HEAD + LAB))
            # live readout box on the panel
            bx, by = x0 + 14, HEAD + LAB + PH - 92
            dr.rounded_rectangle([bx, by, bx + 300, by + 78], radius=10, fill=(15, 23, 42))
            dr.text((bx + 14, by + 8), f"현재 이탈 {cur:6.2f} mm", font=f_val, fill=GREEN if cur <= 1 else RED)
            dr.text((bx + 14, by + 42), f"최대 이탈 {mx:6.2f} mm", font=f_val, fill=GREEN if mx <= 1 else RED)
        centered(dr, TW / 2, HEAD + LAB + PH + 10, foot, f_sub, GREY)
        proc.stdin.write(np.asarray(img).tobytes())

    # summary card
    img = Image.new("RGB", (TW, TH), BG)
    dr = ImageDraw.Draw(img)
    centered(dr, TW / 2, 60, f"결과 요약 — 같은 조건(몸통 흔들림 {a.sway:g} mm)에서 용접선 이탈", f_big, WHITE)
    cols = [TW * 0.45, TW * 0.63, TW * 0.81]
    hy = 170
    for cx, h in zip(cols, ["최대 이탈", "평균 이탈", "허용 1 mm 이내"]):
        centered(dr, cx, hy, h, f_lab, GREY)
    dr.line([(80, hy + 52), (TW - 80, hy + 52)], fill=(51, 65, 85), width=2)
    stats = []
    for k, ((cond, lab, lab2), r) in enumerate(zip(PANELS, runs)):
        devs = np.asarray(r["devs"]) * 1000
        mx, mean, within = devs.max(), devs.mean(), (devs <= TOL * 1000).mean() * 100
        stats.append((lab, mx, mean, within))
        y = hy + 90 + 130 * k
        dr.text((100, y), lab, font=f_big, fill=WHITE)
        dr.text((104, y + 48), lab2, font=f_lab2, fill=GREY)
        centered(dr, cols[0], y + 4, f"{mx:.2f} mm", f_num, GREEN if mx <= 1 else RED)
        centered(dr, cols[1], y + 4, f"{mean:.2f} mm", f_num, GREEN if mean <= 1 else RED)
        centered(dr, cols[2], y + 4, f"{within:.0f} %", f_num, GREEN if within >= 99.5 else RED)
    centered(dr, TW / 2, TH - 70, "허용 오차 1 mm 기준 · 하나의 예시 실행 결과이며, 반복 실험 통계는 summary.csv 참고",
             f_sub, GREY)
    for _ in range(int(a.summary_sec * FPS)):
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close()
    proc.wait()
    for s in stats:
        print(f"{s[0]}: max {s[1]:.2f} mm, mean {s[2]:.2f} mm, within tol {s[3]:.0f} %")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
