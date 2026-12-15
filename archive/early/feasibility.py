"""MuJoCo 실현 가능성 점검: G1 상체 + 용접 토치 + T형 필렛, 조건 R/H0/H1/H2."""
import time
import numpy as np
import mujoco

G1 = "menagerie/unitree_g1/g1.xml"
ARM = [f"right_{n}_joint" for n in
       ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw"]]
BASE = ["bx", "by", "bz", "byaw", "bpitch", "broll"]

# 용접선(월드 좌표, 로봇 정면 +x). 세로판 앞면 x=X0, 바닥판 윗면 z=Z0
X0, Z0 = 0.25, 0.75
Y_START, Y_END = -0.075, -0.325         # 250 mm
TORCH_DIR = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)   # 45° 작업각
SPEED = 0.008                          # 8 mm/s (≈48 cm/min)


def build():
    spec = mujoco.MjSpec.from_file(G1)
    pelvis = spec.body("pelvis")
    for j in list(pelvis.joints):
        spec.delete(j)
    for name, t, ax in [("bx", 2, [1, 0, 0]), ("by", 2, [0, 1, 0]), ("bz", 2, [0, 0, 1]),
                        ("byaw", 3, [0, 0, 1]), ("bpitch", 3, [0, 1, 0]), ("broll", 3, [1, 0, 0])]:
        # 몸통은 매 스텝 강제로 지정(armature가 커서 팔 반력에 밀리지 않음)
        pelvis.add_joint(name=name, type=mujoco.mjtJoint(t), axis=ax, armature=1e6)
    pelvis.pos = [0, 0, 0.79]
    # 토치: 손목 끝에 1 kg, 길이 0.20 m
    wrist = spec.body("right_wrist_yaw_link")
    torch = wrist.add_body(name="torch", pos=[0.05, 0, 0])
    torch.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0.20, 0, 0],
                   size=[0.012, 0, 0], mass=1.0, rgba=[0.8, 0.5, 0.1, 1], contype=0, conaffinity=0)
    torch.add_site(name="tip", pos=[0.20, 0, 0])
    # T형 필렛 부재(시각화용, 충돌 없음)
    wb = spec.worldbody
    yc, L = (Y_START + Y_END) / 2, abs(Y_END - Y_START) + 0.06
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[X0 + 0.05, yc, Z0 - 0.005],
                size=[0.15, L / 2, 0.005], rgba=[.5, .5, .55, 1], contype=0, conaffinity=0)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[X0 + 0.005, yc, Z0 + 0.075],
                size=[0.005, L / 2, 0.075], rgba=[.6, .6, .65, 1], contype=0, conaffinity=0)
    for k in list(spec.keys):
        spec.delete(k)
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.option.gravity = [0, 0, 0]            # 이상적 중력 보상 가정(팔 PD의 정적 처짐 제거)
    m = spec.compile()
    return m


m = build()
d = mujoco.MjData(m)
qadr = np.array([m.joint(n).qposadr[0] for n in ARM])
dadr = np.array([m.joint(n).dofadr[0] for n in ARM])
badr = np.array([m.joint(n).qposadr[0] for n in BASE])
bdadr = np.array([m.joint(n).dofadr[0] for n in BASE])
aid = np.array([m.actuator(n).id for n in ARM])
tip = m.site("tip").id
lo, hi = m.jnt_range[[m.joint(n).id for n in ARM]].T



def reset(base=np.zeros(6)):
    d.qpos[:] = 0
    # 다리·팔 기본 자세
    for i in range(m.njnt):
        n = m.joint(i).name
        if n in ("left_elbow_joint", "right_elbow_joint"):
            d.qpos[m.jnt_qposadr[i]] = 1.0
    d.qpos[badr] = base
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def tip_pose(q, base):
    d.qpos[qadr] = q
    d.qpos[badr] = base
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    R = d.site_xmat[tip].reshape(3, 3)
    return d.site_xpos[tip].copy(), R[:, 0].copy()


SEEDS = [np.array(s) for s in ([0.3, -0.3, 0, 1.0, 0, 0, 0], [-0.5, -0.3, 0.3, 1.2, 0, 0, 0],
                                [-0.8, -0.2, 0, 0.5, 0, -0.5, 0], [0, 0, 0, 0.3, 0, 0, 0],
                                [-0.3, -0.6, 0.5, 1.5, 0.5, 0, 0])]


def ik(p_des, base, q0, iters=60, tol=1e-5):
    q = q0.copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        p, ax = tip_pose(q, base)
        ep = p_des - p
        er = np.cross(ax, TORCH_DIR)
        e = np.r_[ep, 0.3 * er]
        if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 1e-3:
            break
        mujoco.mj_jacSite(m, d, jp, jr, tip)
        J = np.r_[jp[:, dadr], 0.3 * jr[:, dadr]]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + dq, lo, hi)
    p, ax = tip_pose(q, base)
    return q, np.linalg.norm(p_des - p), np.degrees(np.arccos(np.clip(ax @ TORCH_DIR, -1, 1)))


def world_line(part_err):
    """부재 오차(dx,dy,dyaw)를 반영한 실제 용접선 시작·끝(월드)."""
    dx, dy, dyaw = part_err
    c, s = np.cos(dyaw), np.sin(dyaw)
    pts = []
    for y in (Y_START, Y_END):
        v = np.array([X0, y]) - np.array([X0, (Y_START + Y_END) / 2])
        v = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
        pts.append(np.array([X0 + dx + v[0], (Y_START + Y_END) / 2 + dy + v[1], Z0]))
    return pts


def base_to_world(base):
    x, y, z, yaw, pitch, roll = base
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "xyz")
    mujoco.mju_quat2Mat(R, q)
    return np.array([x, y, z]), R.reshape(3, 3)


def sway(t, A, phase):
    """몸통 흔들림: 0.4/1.1/2.3 Hz 사인 합, 병진 진폭 A[m], 회전은 A/0.5 m 레버 기준."""
    f = np.array([0.4, 1.1, 2.3])
    w = np.array([0.6, 0.3, 0.1])
    s = np.array([np.sum(w * np.sin(2 * np.pi * f * t + phase[k])) for k in range(6)])
    return np.r_[A * s[:3], (A / 0.5) * s[3:]]


def run(cond, A, stand_err, part_err, rng, record=False, h2_delay=0.02, h2_noise=0.2e-3):
    p0_true, p1_true = world_line(part_err)
    base_static = np.zeros(6) if cond == "R" else stand_err
    phase = rng.uniform(0, 2 * np.pi, 6)
    A_eff = 0.0 if cond == "R" else A

    # 로봇이 믿는 용접선(월드) 계산
    if cond == "H0":
        plan0, plan1 = world_line((0, 0, 0))       # 도면 그대로, 몸통은 원점에 있다고 믿음
        believed_base = np.zeros(6)
    else:                                            # 터치 센싱: 실제 선을 몸 기준으로 측정
        noise = lambda: rng.normal(0, 0.25e-3 / 2, 3)   # ±0.25 mm ≈ 2σ
        s0 = sway(rng.uniform(0, 2), A_eff, phase)[:3]  # 측정 순간 흔들림이 섞임
        s1 = sway(rng.uniform(0, 2), A_eff, phase)[:3]
        if cond == "H2":                             # 몸통을 실시간 측정하므로 측정값에서 흔들림 제거
            s0 = s1 = np.zeros(3)
        plan0, plan1 = p0_true + noise() - s0, p1_true + noise() - s1
        believed_base = base_static if cond != "R" else np.zeros(6)
        # 몸 기준 측정이므로 believed_base=실제 정지 자세로 두면 등가

    T = np.linalg.norm(p1_true - p0_true) / SPEED
    HOLD = 1.0                                   # 시작점 1 s 대기(아크 스타트), 오차는 이동 구간만 평가
    n0 = int(HOLD / m.opt.timestep)
    n = n0 + int(T / m.opt.timestep)
    # 오프라인 궤적(관절공간) 생성
    q = np.array([0.3, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0])
    q, err, _ = min((ik(plan0, believed_base, sd, iters=300) for sd in SEEDS), key=lambda r: r[1])
    reachable = err < 1e-3
    K = 50
    knots = []
    for s in np.linspace(0, 1, K):
        q, e, ang = ik(plan0 + s * (plan1 - plan0), believed_base, q)
        knots.append(q.copy())
        reachable &= e < 1e-3
    knots = np.array(knots)

    # 시작 자세에서 시뮬레이션
    reset(base_static)
    d.qpos[qadr] = knots[0]
    d.ctrl[aid] = knots[0]
    mujoco.mj_forward(m, d)
    hist = []
    errs = np.zeros(n - n0)
    buf = []
    for k in range(n):
        t = k * m.opt.timestep
        b = base_static + sway(t, A_eff, phase)
        bdot = (sway(t + 1e-3, A_eff, phase) - sway(t, A_eff, phase)) / 1e-3
        d.qpos[badr] = b
        d.qvel[bdadr] = bdot
        s = max(0.0, t - HOLD) / T
        qcmd = knots[0] + 0 * s
        idx = s * (K - 1)
        i0 = min(int(idx), K - 2)
        qcmd = knots[i0] + (idx - i0) * (knots[i0 + 1] - knots[i0])
        if cond == "H2" and k % 10 == 0:           # 100 Hz 실시간 보상(지연·잡음 포함)
            buf.append(b + np.r_[rng.normal(0, h2_noise, 3), rng.normal(0, h2_noise / 0.5, 3)])
            meas = buf[max(0, len(buf) - 1 - int(h2_delay / (10 * m.opt.timestep)))]
            target = plan0 + s * (plan1 - plan0)
            qsave = d.qpos.copy()
            qh, _, _ = ik(target, meas, qcmd, iters=3)
            d.qpos[:] = qsave
            mujoco.mj_forward(m, d)
            h2cmd = qh
        if cond == "H2":
            qcmd = h2cmd
        d.ctrl[aid] = qcmd
        mujoco.mj_step(m, d)
        p = d.site_xpos[tip]
        # 실제 용접선까지의 수직 거리
        u = (p1_true - p0_true) / np.linalg.norm(p1_true - p0_true)
        v = p - p0_true
        if k >= n0:
            errs[k - n0] = np.linalg.norm(v - (v @ u) * u)
        if record and k % 50 == 0:
            hist.append(p.copy())
    return dict(reachable=bool(reachable), max_mm=errs.max() * 1e3,
                rms_mm=np.sqrt((errs ** 2).mean()) * 1e3, steps=n, errs=errs, hist=np.array(hist))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print(f"model nq={m.nq} nv={m.nv} nu={m.nu} dt={m.opt.timestep}")

    # 1) 도달성: 서는 위치 ±50 mm / ±5°, 부재 ±10 mm / ±3° 극단 조합
    worst = 0
    fails = 0
    q = np.array([0.3, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0])
    for sx in (-0.05, 0.05):
        for sy in (-0.05, 0.05):
            for syaw in np.radians([-5, 5]):
                for pdx in (-0.01, 0.01):
                    for pyaw in np.radians([-3, 3]):
                        base = np.array([sx, sy, 0, syaw, 0, 0])
                        p0, p1 = world_line((pdx, 0.01, pyaw))
                        qq = min((ik(p0, base, sd, iters=300) for sd in SEEDS), key=lambda r: r[1])[0]
                        for s in np.linspace(0, 1, 11):
                            qq, e, ang = ik(p0 + s * (p1 - p0), base, qq, iters=200)
                            worst = max(worst, e)
                            fails += e > 1e-3
    print(f"[도달성] 극단 오차 조합 32개 × 11점: 실패 {fails}점, 최대 IK 잔차 {worst*1e3:.3f} mm")

    # 2) 조건별 소량 몬테카를로
    for A in (0.0, 0.002, 0.005):
        for cond in ("R", "H0", "H1", "H2"):
            res = []
            t0 = time.time()
            for _ in range(5):
                se = np.r_[rng.uniform(-0.05, 0.05, 2), 0, np.radians(rng.uniform(-5, 5)), 0, 0]
                pe = (rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), np.radians(rng.uniform(-3, 3)))
                res.append(run(cond, A, se, pe, rng))
            dt = (time.time() - t0) / len(res)
            mx = [r["max_mm"] for r in res]
            print(f"A={A*1e3:.0f}mm {cond:>2}: 최대오차 중앙값 {np.median(mx):7.2f} mm "
                  f"(범위 {min(mx):.2f}~{max(mx):.2f}), 도달 {sum(r['reachable'] for r in res)}/5, "
                  f"시행당 {dt:.1f}s ({res[0]['steps']} step)")
