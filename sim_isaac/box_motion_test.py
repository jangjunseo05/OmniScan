"""속 물건이 움직이는 박스의 검증, 밀기, 뒤집기 시험 (창 없이 실행).

실행: C:\\isaacsim\\python.bat sim_isaac\\box_motion_test.py --check --push --flip
  --check  속 물건이 박스를 뚫고 나가지 않는지, 무게와 무게중심이 물리 법칙대로 나오는지 확인
  --push   손끝 폭과 넓은 푸셔로 밀 때 박스가 얼마나 도는지 비교
  --flip   집어서 180도 뒤집는 동안 무게중심 이동과 그리퍼에 필요한 힘을 계산
  --runs N 무작위 박스 개수 (기본 12)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys

if "--headless" not in sys.argv:
    sys.argv.append("--headless")  # workcell_scene을 불러오는 순간 Isaac Sim이 켜진다
import workcell_scene as ws
import numpy as np
import omni.replicator.core as rep
import yaml
from box_model import Content, inner_size_mm, sample_content, wxyz_to_matrix
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from PIL import Image
from pxr import PhysxSchema, UsdGeom, UsdPhysics

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
parser.add_argument("--push", action="store_true")
parser.add_argument("--flip", action="store_true")
parser.add_argument("--runs", type=int, default=12)
args, _ = parser.parse_known_args()

G = 9.81
FRAME = 1 / 60  # simulation_app.update() 한 번에 흐르는 시간 (s)
BOX, ITEM = "/World/box", "/World/box_content"
HOLD_MASS = 5.0  # 꽉 잡힌 박스를 흉내 내는 무게 (kg). 속 물건이 부딪혀도 밀리지 않을 만큼 무겁게
PADS_MM = {"기본 손끝 14x25": (14, 25), "넓은 패드 30x30": (30, 30)}


def state(prim: RigidPrim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """위치 (N,3) m, 회전 (N,4) wxyz, 선속도 (N,3) m/s"""
    p, q = (np.asarray(a.numpy(), float) for a in prim.get_world_poses())
    return p, q, np.asarray(prim.get_velocities()[0].numpy(), float)


def com_in_box(cfg: dict, content: Content, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(박스 전체 무게중심, 속 물건 중심). 둘 다 박스 좌표계, mm. 첫 행이 껍데기, 둘째 행이 속 물건."""
    item = wxyz_to_matrix(q[0]).T @ (p[1] - p[0]) * 1000
    shell = cfg["box"]["shell_mass"]
    return item * content.mass_g / (content.mass_g + shell), item


def escape_mm(cfg: dict, content: Content, p: np.ndarray, q: np.ndarray) -> float:
    """속 물건의 가장 바깥 점이 안쪽 벽을 넘어간 거리 (mm). 0 이하면 안에 있다."""
    shell = wxyz_to_matrix(q[0])
    item = shell.T @ (p[1] - p[0]) * 1000
    half = np.asarray(content.size_mm) / 2
    # 네모는 회전한 상태에서 각 축으로 뻗는 길이를 쓴다 (꼭짓점 8개의 최댓값과 같다)
    extent = half if content.shape == "ball" else np.abs(shell.T @ wxyz_to_matrix(q[1])) @ half
    inner = inner_size_mm(cfg["box"]["size"], cfg["box"]["wall"]) / 2
    return float(np.max(np.abs(item) + extent - inner))


def stop() -> None:
    ws.app_utils.stop()
    ws.simulation_app.update()


# ---------------------------------------------------------------- 검증
def check_weight(cfg: dict, content: Content) -> None:
    """속 물건은 자기 무게만큼, 바닥은 박스 전체 무게만큼 힘을 받아야 한다."""
    s = ws.Scene(cfg)
    z0, h = cfg["plane_height"], cfg["box"]["size"][2]
    floor = s.block("/World/Floor", (0, 0, z0 / 2), (400, 400, z0), (0.8, 0.8, 0.8)).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(floor).CreateKinematicEnabledAttr(True)
    s.box(BOX, 0, (0, 0, z0 + h / 2 + 0.5), 0, "top", content, loose=True)
    for path in (BOX, ITEM, "/World/Floor"):
        PhysxSchema.PhysxContactReportAPI.Apply(s.stage.GetPrimAtPath(path)).CreateThresholdAttr(0)
    for path in (BOX, ITEM):  # 멈춘 물체는 엔진이 계산을 쉬어 힘이 0으로 나온다
        PhysxSchema.PhysxRigidBodyAPI(s.stage.GetPrimAtPath(path)).CreateSleepThresholdAttr(0)
    item = RigidPrim(paths=[ITEM], contact_filter_paths=[BOX])
    shell = RigidPrim(paths=[BOX], contact_filter_paths=["/World/Floor"])
    ws.app_utils.play()
    ws.step(120)
    dt = 1 / ws.PHYSICS_HZ
    samples = []

    def read(*_args, **_kwargs) -> None:
        samples.append([float(v.get_contact_force_matrix(dt=dt).numpy()[0, 0, 2]) for v in (item, shell)])

    # 접촉력은 계산 단계마다 크게 달라질 수 있어, 화면 갱신마다가 아니라 모든 물리 단계에서 읽어 평균한다
    handle = SimulationManager.register_callback(read, SimulationEvent.PHYSICS_POST_STEP)
    ws.step(60)
    SimulationManager.deregister_callback(handle)
    got = np.mean(samples, axis=0) / G * 1000
    want = (content.mass_g, content.mass_g + cfg["box"]["shell_mass"])
    stop()
    print(f"[검증] 무게: 속 물건 {got[0]:.1f}g (정답 {want[0]:.1f}), 바닥이 받는 전체 {got[1]:.1f}g (정답 {want[1]:.1f})", flush=True)


def check_tip(cfg: dict) -> None:
    """받침 밖으로 내민 박스는 무게중심이 모서리를 넘을 때만 떨어져야 한다."""
    length, _, h = cfg["box"]["size"]
    z0 = cfg["plane_height"]
    free = (inner_size_mm(cfg["box"]["size"], cfg["box"]["wall"])[0] - 30) / 2
    mass = 50.0
    com = free * mass / (mass + cfg["box"]["shell_mass"])
    for sign, edge in ((1, com - 4), (1, com + 4), (-1, com - 4)):
        s = ws.Scene(cfg)
        # 받침의 오른쪽 끝이 박스 중심에서 edge만큼 떨어진 곳에 온다
        s.block("/World/Ledge", (edge - 150, 0, z0 / 2), (300, 200, z0), (0.8, 0.8, 0.8))
        s.box(BOX, 0, (0, 0, z0 + h / 2 + 0.3), 0, "top", Content("box", (30, 30, 30), mass, (sign * free, 0, -3.5)), loose=True)
        ws.app_utils.play()
        ws.step(90)
        p, _, _ = state(RigidPrim(paths=[BOX, ITEM]))
        stop()
        fell = p[0, 2] * 1000 < z0 + h / 2 - 5
        want = sign * com > edge
        print(
            f"[검증] 받침 끝 {edge:+.0f}mm, 무게중심 {sign * com:+.0f}mm: {'떨어짐' if fell else '버팀'} "
            f"(정답 {'떨어짐' if want else '버팀'}) {'OK' if fell == want else '불일치'}",
            flush=True,
        )


def check_drop(cfg: dict, contents: list[Content]) -> None:
    """10cm 높이에서 떨어뜨려도 속 물건이 박스 안에 있어야 한다."""
    z0, h = cfg["plane_height"], cfg["box"]["size"][2]
    worst = -99.0
    for content in contents:
        s = ws.Scene(cfg)
        s.block("/World/Floor", (0, 0, z0 / 2), (600, 600, z0), (0.8, 0.8, 0.8))
        s.box(BOX, 0, (0, 0, z0 + h / 2 + 100), 0, "top", content, loose=True)
        ws.app_utils.play()
        bodies = RigidPrim(paths=[BOX, ITEM])
        for _ in range(60):
            ws.step(1)
            p, q, _ = state(bodies)
            worst = max(worst, escape_mm(cfg, content, p, q))
        stop()
    print(f"[검증] 10cm 낙하 {len(contents)}개: 벽을 넘은 거리 최대 {worst:.1f}mm {'OK' if worst < cfg['box']['wall'] else '뚫고 나감'}", flush=True)


# ---------------------------------------------------------------- 밀기
def push_once(cfg: dict, content: Content | None, blade: float, loose: bool) -> dict:
    """혼자 있는 박스의 옆면 한가운데를 폭 방향으로 40mm 민다."""
    push_mm, gap, speed = 40.0, 6.0, 60.0
    _, width, height = cfg["box"]["size"]
    s = ws.Scene(cfg)
    z0 = cfg["plane_height"]
    zc = z0 + height / 2
    s.block("/World/Floor", (0, 0, z0 / 2), (800, 800, z0), (0.8, 0.8, 0.8))
    s.box(BOX, 0, (0, 0, zc + 0.5), 0, "top", content, loose)
    start = -width / 2 - gap - 5
    prim = s.block("/World/pusher", (0, start, zc), (blade, 10, 25), (0.9, 0.2, 0.1)).GetPrim()
    # 푸셔: 중력과 회전을 끄고 일정한 속도로 움직이는 무거운 물체 (로봇은 위치를 강하게 유지한다고 가정)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(2.0)
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateDisableGravityAttr(True)
    body.CreateLockedRotAxisAttr(7)
    body.CreateLockedPosAxisAttr(5)  # y로만 움직인다

    ws.app_utils.play()
    ws.step(60)
    moving = loose and content is not None
    bodies, pusher = RigidPrim(paths=[BOX, ITEM] if moving else [BOX]), RigidPrim(paths=["/World/pusher"])
    p0, q0, _ = state(bodies)
    goal, track, worst = (start + gap + push_mm) / 1000, [], -99.0
    for _ in range(600):
        pusher.set_velocities(linear_velocities=[0, speed / 1000, 0], angular_velocities=[0, 0, 0])
        ws.step(1)
        if moving:
            p, q, _ = state(bodies)
            com, _ = com_in_box(cfg, content, p, q)
            track.append(com)
            worst = max(worst, escape_mm(cfg, content, p, q))
        if state(pusher)[0][0, 1] >= goal:
            break
    else:
        raise RuntimeError("푸셔가 목표 위치까지 가지 못했다")
    pusher.set_velocities(linear_velocities=[0, 0, 0], angular_velocities=[0, 0, 0])
    ws.step(30)
    _, q1, _ = state(bodies)
    stop()
    forward = wxyz_to_matrix(q0[0]).T @ wxyz_to_matrix(q1[0])
    turn = math.degrees(math.atan2(forward[1, 0], forward[0, 0]))
    drift = float(np.linalg.norm(np.ptp(np.array(track), axis=0))) if track else 0.0
    return {"turn": turn, "com_drift": drift, "escape": worst}


def push_test(cfg: dict, contents: list[Content]) -> None:
    print(f"[밀기] 박스 옆면 한가운데를 40mm 밀기, 무작위 박스 {len(contents)}개", flush=True)
    for blade in cfg["push_test"]["blade_widths"]:
        for loose in (False, True):
            r = [push_once(cfg, c, blade, loose) for c in contents]
            turn = np.abs([x["turn"] for x in r])
            row = f"[밀기]   폭 {blade}mm, {'움직임' if loose else '고정  '}: 회전 중앙값 {np.median(turn):.1f}°, 최대 {turn.max():.1f}°, 10° 넘게 돈 박스 {(turn > 10).sum()}개"
            if loose:
                row += f", 무게중심 이동 최대 {max(x['com_drift'] for x in r):.1f}mm, 벽을 넘은 거리 최대 {max(x['escape'] for x in r):.1f}mm"
            print(row, flush=True)


# ---------------------------------------------------------------- 뒤집기
def pad_radius_mm(pad: tuple[float, float]) -> float:
    """패드 전체에 고르게 눌린다고 볼 때, 비틀림에 버티는 유효 반지름 = 중심까지 거리의 평균"""
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, 201) * pad[0], np.linspace(-0.5, 0.5, 201) * pad[1])
    return float(np.hypot(x, y).mean())


def flip_once(cfg: dict, content: Content, axis: int, seconds: float, frames: list | None = None) -> dict:
    """공중에 잡은 박스를 180도 돌린다. axis 0: 길이 방향 축(손목 회전), 1: 집게가 조이는 축(앞뒤로 넘기기)."""
    s = ws.Scene(cfg)
    center = np.array([0, 0, 0.25])
    s.box(BOX, 0, center * 1000, 0, "top", content, loose=True, xray=True)
    prim = s.stage.GetPrimAtPath(BOX)
    UsdPhysics.MassAPI(prim).GetMassAttr().Set(HOLD_MASS)
    UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr().Set((0.02, 0.02, 0.02))
    PhysxSchema.PhysxRigidBodyAPI(prim).CreateDisableGravityAttr(True)
    cam = None
    if frames is not None:
        s.block("/World/Back", (0, 260, 250), (700, 4, 500), (0.93, 0.93, 0.92), collide=False)
        ball = UsdGeom.Sphere.Define(s.stage, "/World/com")
        ball.CreateRadiusAttr(0.003)
        ball.CreateDisplayColorAttr([(0.95, 0.1, 0.1)])
        cam = s.camera("flip", (40, -230, 300), (0, 0, 250), 34, (480, 360))
    ws.app_utils.play()
    bodies, hand = RigidPrim(paths=[BOX, ITEM]), RigidPrim(paths=[BOX])
    n, rest = round(seconds / FRAME), 30
    coms, loads, worst = [], [], -99.0
    prev_v, shots = None, {10, rest + n // 2, rest + n * 3 // 4, rest + n + rest - 1}
    for i in range(rest + n + rest):
        u = np.clip((i - rest + 1) / n, 0, 1)
        angle = math.pi * (3 * u**2 - 2 * u**3)  # 부드럽게 출발하고 멈춘다
        p, q, v = state(bodies)
        r = wxyz_to_matrix(q[0])
        now = math.atan2(r[2, 1], r[1, 1]) if axis == 0 else math.atan2(r[0, 2], r[0, 0])
        error = (angle - now + math.pi) % (2 * math.pi) - math.pi
        spin = [0.0, 0.0, 0.0]
        spin[axis] = error / FRAME
        hand.set_velocities(linear_velocities=list((center - p[0]) / FRAME), angular_velocities=spin)
        ws.step(1)

        p, q, v = state(bodies)
        r = wxyz_to_matrix(q[0])
        com, item = com_in_box(cfg, content, p, q)
        coms.append(com)
        worst = max(worst, escape_mm(cfg, content, p, q))
        if prev_v is not None:
            # 속 물건의 속도 변화에서 거꾸로 구한, 박스가 속 물건에게서 받는 힘 (1/60초 평균)
            accel = (v[1] - prev_v) / FRAME
            force = -(content.mass_g / 1000) * (accel + np.array([0, 0, G]))
            force_box = r.T @ force
            torque = np.cross(item / 1000, force_box)
            force_box = force_box + r.T @ np.array([0, 0, -G * cfg["box"]["shell_mass"] / 1000])
            # 집게는 폭 방향(y)으로 조인다. 나머지 두 방향의 힘과 y축 비틀림을 마찰로 버텨야 한다
            loads.append((math.hypot(force_box[0], force_box[2]), abs(torque[1]), abs(force_box[1])))
        prev_v = v[1].copy()
        if cam and i in shots:
            UsdGeom.XformCommonAPI(ball).SetTranslate(tuple(map(float, p[0] + r @ com / 1000)))
            frames.append(shoot(cam, (480, 360)))
    stop()
    load = np.array(loads)
    need = {}
    for name, pad in PADS_MM.items():
        grip = np.hypot(load[:, 0], load[:, 1] / (pad_radius_mm(pad) / 1000)) / 2  # 패드 두 장이 나눠 버틴다
        for mu in cfg["flip_test"]["pad_friction"]:
            need[name, mu] = float((grip / mu + load[:, 2]).max())
    coms = np.array(coms)
    return {"coms": coms, "range": np.ptp(coms, axis=0), "need": need, "escape": worst, "final_angle": math.degrees(now)}


def shoot(camera: str, res: tuple[int, int]) -> Image.Image:
    rp = rep.create.render_product(camera, res)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(rp)
    rep.orchestrator.step(rt_subframes=24, delta_time=0.0, pause_timeline=False)
    image = Image.fromarray(np.asarray(rgb.get_data())[..., :3].copy())
    rgb.detach()
    rp.destroy()
    return image


def flip_test(cfg: dict, contents: list[Content]) -> None:
    for axis, title in ((0, "손목 회전으로 뒤집기"), (1, "앞뒤로 넘겨 뒤집기")):
        for seconds in (2.0, 0.7):
            r = [flip_once(cfg, c, axis, seconds) for c in contents]
            span = np.array([x["range"] for x in r])
            print(
                f"[뒤집기] {title} {seconds}초, 박스 {len(r)}개: 무게중심 이동 최대 길이 {span[:, 0].max():.0f} 폭 {span[:, 1].max():.0f} "
                f"높이 {span[:, 2].max():.0f}mm, 벽을 넘은 거리 최대 {max(x['escape'] for x in r):.1f}mm",
                flush=True,
            )
            for pad in PADS_MM:
                row = ", ".join(f"마찰 {mu} → {max(x['need'][pad, mu] for x in r):.1f}N" for mu in cfg["flip_test"]["pad_friction"])
                print(f"[뒤집기]   필요한 조임 힘 최대, {pad}: {row}", flush=True)


def flip_picture(cfg: dict) -> None:
    """공과 네모가 든 박스를 앞뒤로 넘기는 장면을 저장하고, 무게중심 기록을 CSV로 남긴다."""
    samples = {
        "공": Content("ball", (28, 28, 28), 60, (-20, 0, -4.5)),
        "네모": Content("box", (30, 28, 24), 60, (-20, 0, -6.5)),
    }
    rows, table = [], []
    for name, content in samples.items():
        frames: list[Image.Image] = []
        r = flip_once(cfg, content, 1, 1.5, frames)
        rows.append(np.hstack([np.asarray(f) for f in frames]))
        table += [(name, round(i * FRAME, 4), *np.round(c, 2)) for i, c in enumerate(r["coms"])]
    ws.OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(ws.OUT / "flip_inside.png")
    with (ws.OUT / "flip_com.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["내용물", "시간_s", "무게중심_길이_mm", "무게중심_폭_mm", "무게중심_높이_mm"])
        w.writerows(table)
    print("[저장] flip_inside.png, flip_com.csv", flush=True)


def main() -> None:
    cfg = yaml.safe_load((ws.HERE / "workcell.yaml").read_text(encoding="utf-8"))
    rng = np.random.default_rng(cfg["content"]["seed"])
    contents = [sample_content(rng, cfg["box"], cfg["content"]) for _ in range(args.runs)]
    if args.check:
        check_weight(cfg, Content("box", (40, 25, 25), 50, (10, 0, -6)))
        check_weight(cfg, Content("ball", (28, 28, 28), 80, (0, 0, -4.5)))
        check_tip(cfg)
        check_drop(cfg, contents)
    if args.push:
        push_test(cfg, contents)
    if args.flip:
        flip_test(cfg, contents)
        flip_picture(cfg)


if __name__ == "__main__":
    try:
        main()
    finally:
        ws.simulation_app.close()
