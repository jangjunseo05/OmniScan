"""워크셀 장면 생성.

설정 파일을 읽어 작업면, Arm 1(푸셔), Arm 2(집기), 상단 카메라, 스캔 슬롯, 격리 트레이,
박스 더미를 한 MuJoCo 모델로 만든다. 더미는 시드와 밀집도 수준으로 재현된다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .config import Config
from .geometry import rect_inside_range, rects_overlap, rot2, yaw_to_quat
from .paths import require_so101

DENSITY_LEVELS = ("low", "medium", "high")
ARM_NAMES = ("arm1", "arm2")
BARCODE_AXES = {  # 바코드 판이 붙는 면의 법선 (박스 좌표계)
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "side": (0.0, 1.0, 0.0),
    "end": (1.0, 0.0, 0.0),
}
PARKING_X = 5.0  # 치운 박스를 옮겨 두는 곳(시야 밖)

# 충돌 비트: 같은 팔의 링크끼리는 부딪히지 않고, 박스·작업면·상대 팔과는 부딪힌다.
_WORLD_BIT, _ARM_BITS = 1, {"arm1": 2, "arm2": 4}

# 그리퍼 손가락의 충돌 형상. gripperframe 좌표계에서 (중심, 반치수)로 적는다.
# x = 도구 축(끝 방향), y = 손가락 폭, z = 집는 방향. SO-101 메시의 꼭짓점 범위를 재서 정했다.
_FIXED_BODY, _JAW_BODY = "gripper", "moving_jaw_so101_v1"
_GRIPPER_PADS = (
    # (이름, 몸체, 중심, 반치수(y는 설정의 pad_half_width로 덮어쓴다), 패드인가)
    ("fixed_pad", _FIXED_BODY, (-0.028, 0.0, -0.006), (0.032, None, 0.005), True),
    ("palm", _FIXED_BODY, (-0.081, -0.002, 0.005), (0.019, 0.026, 0.032), False),
    # 움직이는 손가락은 안쪽 면이 끝에서 4mm 튀어나와 있다(턱). 몸통과 턱을 따로 둔다.
    ("jaw_pad", _JAW_BODY, (-0.0045, 0.0, 0.022), (0.0105, None, 0.006), True),
    ("jaw_finger", _JAW_BODY, (-0.030, 0.0, 0.025), (0.015, None, 0.005), True),
    ("jaw_base", _JAW_BODY, (-0.065, 0.0, 0.028), (0.020, 0.024, 0.010), False),
)


@dataclass(frozen=True)
class BoxSpec:
    """박스 하나의 규격과 처음 자세."""

    id: int
    size: tuple[float, float, float]  # 길이(x), 폭(y), 높이(z)
    mass: float
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]  # (w, x, y, z)
    barcode_face: str = "top"
    rgba: tuple[float, float, float, float] = (0.72, 0.55, 0.36, 1.0)

    @property
    def name(self) -> str:
        return f"box{self.id}"


@dataclass
class SceneInfo:
    """컴파일한 모델에서 필요한 이름과 치수."""

    boxes: list[BoxSpec]
    box_body: dict[int, str] = field(default_factory=dict)
    box_geom: dict[int, str] = field(default_factory=dict)
    barcode_geom: dict[int, str] = field(default_factory=dict)
    arm_prefix: dict[str, str] = field(default_factory=dict)
    camera: str = "top"


# ---------------------------------------------------------------- 더미 생성


def _random_box(rng: np.random.Generator, cfg: Config) -> tuple[tuple[float, float, float], float, tuple]:
    nominal = np.array(cfg.boxes.nominal_size, dtype=float)
    jitter = float(cfg.boxes.size_jitter)
    size = nominal * rng.uniform(1.0 - jitter, 1.0 + jitter, size=3)
    mass = float(rng.uniform(*cfg.boxes.mass_range))
    # 골판지 색 근처에서 조금씩 다르게
    shade = rng.uniform(0.85, 1.15)
    tint = rng.uniform(-0.05, 0.05, size=3)
    rgb = np.clip(np.array([0.72, 0.55, 0.36]) * shade + tint, 0.2, 0.95)
    return tuple(float(v) for v in size), mass, (*[float(v) for v in rgb], 1.0)


def _separated_layout(rng, cfg, sizes, level) -> list[tuple[float, float, float]]:
    """서로 떨어진 배치. (x, y, yaw) 목록."""
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    gap = float(level.min_gap)
    for _ in range(200):
        placed: list[tuple[float, float, float]] = []
        for size in sizes:
            half = np.array(size[:2]) / 2.0
            for _ in range(200):
                yaw = float(rng.uniform(-math.pi, math.pi))
                center = np.array([rng.uniform(*zone_x), rng.uniform(*zone_y)])
                if not rect_inside_range(center, half, yaw, zone_x, zone_y, margin=0.005):
                    continue
                if any(
                    rects_overlap(center, half, yaw, np.array(p[:2]), np.array(s[:2]) / 2.0, p[2], margin=gap)
                    for p, s in zip(placed, sizes)
                ):
                    continue
                placed.append((float(center[0]), float(center[1]), yaw))
                break
            else:
                break
        if len(placed) == len(sizes):
            return placed
    raise RuntimeError("떨어진 배치를 만들지 못했다. 작업 구역이 좁거나 박스가 너무 많다.")


def _packed_layout(rng, cfg, sizes, gap: float) -> list[tuple[float, float, float]]:
    """서로 밀착한 배치. 박스를 하나씩 기존 박스의 옆면에 붙여 덩어리를 만든다."""
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    for _ in range(300):
        # 덩어리 좌표계에서 축에 맞춰 놓는다. 박스마다 0도 또는 90도로 돌린다.
        halves, centers, quarter = [], [], []
        ok = True
        for size in sizes:
            turned = bool(rng.integers(0, 2))
            half = np.array([size[1], size[0]] if turned else [size[0], size[1]]) / 2.0
            if not centers:
                halves.append(half), centers.append(np.zeros(2)), quarter.append(turned)
                continue
            candidates = []
            for _ in range(24):
                anchor = int(rng.integers(0, len(centers)))
                side = int(rng.integers(0, 4))
                axis = side % 2  # 0: x쪽 면, 1: y쪽 면
                sign = 1.0 if side < 2 else -1.0
                offset_limit = halves[anchor][1 - axis] + half[1 - axis] - 0.012
                center = centers[anchor].copy()
                center[axis] += sign * (halves[anchor][axis] + half[axis] + gap)
                center[1 - axis] += rng.uniform(-offset_limit, offset_limit) * 0.6
                if any(
                    abs(center[0] - c[0]) < h[0] + half[0] + gap * 0.5 and abs(center[1] - c[1]) < h[1] + half[1] + gap * 0.5
                    for c, h in zip(centers, halves)
                ):
                    continue
                candidates.append(center)
            if not candidates:
                ok = False
                break
            centroid = np.mean(centers, axis=0)
            best = min(candidates, key=lambda c: float(np.linalg.norm(c - centroid)))
            halves.append(half), centers.append(best), quarter.append(turned)
        if not ok:
            continue
        # 덩어리 전체를 무작위로 돌리고 작업 구역 가운데 근처에 둔다.
        cluster_yaw = float(rng.uniform(-math.pi, math.pi))
        centers_arr = np.array(centers)
        lo, hi = (centers_arr - np.array(halves)).min(0), (centers_arr + np.array(halves)).max(0)
        centers_arr = (centers_arr - (lo + hi) / 2.0) @ rot2(cluster_yaw).T
        zone_center = np.array([sum(zone_x) / 2.0, sum(zone_y) / 2.0])
        shift = zone_center + rng.uniform(-0.015, 0.015, size=2)
        layout = []
        inside = True
        for center, size, turned in zip(centers_arr, sizes, quarter):
            yaw = cluster_yaw + (math.pi / 2.0 if turned else 0.0)
            world = center + shift
            if not rect_inside_range(world, np.array(size[:2]) / 2.0, yaw, zone_x, zone_y, margin=0.003):
                inside = False
                break
            layout.append((float(world[0]), float(world[1]), float(yaw)))
        if inside:
            return layout
    raise RuntimeError("밀착 배치를 만들지 못했다. 작업 구역이 좁거나 박스가 너무 많다.")


def generate_pile(cfg: Config, density: str, seed: int) -> list[BoxSpec]:
    """밀집도 수준과 시드로 박스 더미를 만든다. 같은 입력이면 같은 더미가 나온다."""
    if density not in DENSITY_LEVELS:
        raise ValueError(f"밀집도는 {DENSITY_LEVELS} 중 하나다: {density}")
    level = cfg.density[density]
    rng = np.random.default_rng([DENSITY_LEVELS.index(density), int(seed)])
    count = int(level.count)
    drawn = [_random_box(rng, cfg) for _ in range(count)]
    sizes = [d[0] for d in drawn]
    face = str(cfg.boxes.barcode_face)

    poses: list[tuple[tuple[float, float, float], float]] = []  # ((x, y, z), yaw)
    if level.layout == "separated":
        for (x, y, yaw), size in zip(_separated_layout(rng, cfg, sizes, level), sizes):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
    elif level.layout == "packed":
        for (x, y, yaw), size in zip(_packed_layout(rng, cfg, sizes, float(level.gap)), sizes):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
    elif level.layout == "stacked":
        base_count = int(rng.integers(level.base_count[0], level.base_count[1] + 1))
        base = _packed_layout(rng, cfg, sizes[:base_count], float(level.gap))
        for (x, y, yaw), size in zip(base, sizes[:base_count]):
            poses.append(((x, y, size[2] / 2.0 + 0.001), yaw))
        # 위층 박스는 아래층 박스 하나의 중심 근처에 올린다. 덩어리 가장자리에 걸쳐 놓으면
        # 미끄러져 작업면 밖으로 떨어지는 일이 생긴다.
        base_rects = [(np.array(p[:2]), np.array(s[:2]) / 2.0, p[2], s[2]) for p, s in zip(base, sizes[:base_count])]
        jitter = float(level.top_jitter)
        upper: list[tuple[np.ndarray, np.ndarray, float, float]] = []  # 중심, 반치수, 회전각, 윗면 높이
        anchors = list(rng.permutation(base_count))
        for size in sizes[base_count:]:
            half = np.array(size[:2]) / 2.0
            center, yaw = None, 0.0
            for anchor in anchors:
                anchor_center, _, anchor_yaw, _ = base_rects[anchor]
                for attempt in range(20):
                    # 처음에는 조금 비틀어 올리고, 자리가 없으면 아래 박스와 나란히 올린다.
                    spread = jitter if attempt < 15 else 0.0
                    trial = anchor_center + rng.uniform(-spread, spread, size=2)
                    trial_yaw = anchor_yaw + float(rng.uniform(-0.45, 0.45)) * (1.0 if attempt < 15 else 0.0)
                    trial_yaw += math.pi / 2.0 * float(rng.integers(0, 2)) if attempt < 10 else 0.0
                    if not any(rects_overlap(trial, half, trial_yaw, c, h, y, margin=0.003) for c, h, y, _ in upper):
                        center, yaw = trial, trial_yaw
                        break
                if center is not None:
                    anchors.remove(anchor)
                    break
            if center is None:  # 2층에 자리가 없으면 3층으로 올린다
                anchor_center, _, anchor_yaw, _ = base_rects[anchors.pop(0)]
                center, yaw = anchor_center.copy(), anchor_yaw
            below = [h for c, hf, y, h in base_rects if rects_overlap(center, half, yaw, c, hf, y)]
            below += [top for c, hf, y, top in upper if rects_overlap(center, half, yaw, c, hf, y)]
            z = max(below) + float(level.drop_height) + size[2] / 2.0
            upper.append((center, half, yaw, z + size[2] / 2.0))
            poses.append(((float(center[0]), float(center[1]), z), float(yaw)))
    else:
        raise ValueError(f"알 수 없는 배치 방식: {level.layout}")

    boxes = []
    for index, ((size, mass, rgba), (pos, yaw)) in enumerate(zip(drawn, poses)):
        boxes.append(
            BoxSpec(
                id=index,
                size=size,
                mass=mass,
                pos=tuple(float(v) for v in pos),
                quat=tuple(float(v) for v in yaw_to_quat(yaw)),
                barcode_face=face,
                rgba=rgba,
            )
        )
    return boxes


# ---------------------------------------------------------------- 모델 만들기


def _site_to_body_frames() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """gripperframe 좌표계를 그리퍼 두 몸체의 좌표계로 옮기는 (회전, 이동)."""
    model = mujoco.MjModel.from_xml_path(str(require_so101()))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    site = model.site("gripperframe").id
    site_rot, site_pos = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
    frames = {}
    for name in (_FIXED_BODY, _JAW_BODY):
        body = model.body(name).id
        body_rot, body_pos = data.xmat[body].reshape(3, 3), data.xpos[body]
        frames[name] = (body_rot.T @ site_rot, body_rot.T @ (site_pos - body_pos))
    return frames


def _prepare_arm(cfg: Config, arm: str, frames) -> mujoco.MjSpec:
    """팔 하나의 모델을 불러 충돌 설정을 바꾸고 손가락 충돌 형상을 붙인다."""
    spec = mujoco.MjSpec.from_file(str(require_so101()))
    bit = _ARM_BITS[arm]
    affinity = _WORLD_BIT | sum(b for a, b in _ARM_BITS.items() if a != arm)
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = bit, affinity
    # 그리퍼 메시는 볼록 껍질로 충돌을 계산해 두 손가락 사이 공간까지 채워 버린다.
    # 메시 충돌을 끄고 손가락·손바닥을 상자 도형으로 대신한다.
    half_width = float(cfg.gripper.pad_half_width)
    for body_name in (_FIXED_BODY, _JAW_BODY):
        for geom in spec.body(body_name).geoms:
            geom.contype, geom.conaffinity = 0, 0
    for name, body_name, center, half, is_pad in _GRIPPER_PADS:
        rot, shift = frames[body_name]
        size = [half[0], half_width if half[1] is None else half[1], half[2]]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        geom = spec.body(body_name).add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=rot @ np.array(center) + shift,
            quat=quat,
            size=size,
            contype=bit,
            conaffinity=affinity,
            group=3,
            mass=0.0,
            rgba=[0.2, 0.6, 0.9, 0.4],
        )
        if is_pad:
            geom.condim = 4
            geom.friction = [float(cfg.gripper.pad_friction), float(cfg.gripper.pad_torsional_friction), 0.0001]
            geom.priority = 1  # 패드와 박스의 접촉은 패드의 마찰 계수와 접촉 강성을 쓴다
            geom.solref = [float(v) for v in cfg.gripper.pad_solref]
    torque = float(cfg.gripper.max_torque)
    for actuator in spec.actuators:
        if actuator.name == "gripper":
            actuator.forcerange = [-torque, torque]
    return spec


def build_model(cfg: Config, boxes: list[BoxSpec]) -> tuple[mujoco.MjModel, SceneInfo]:
    """워크셀 전체를 한 모델로 만든다."""
    world = mujoco.MjSpec()
    world.option.timestep = float(cfg.sim.timestep)
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    world.option.impratio = float(cfg.sim.impratio)
    world.visual.global_.offwidth = max(int(cfg.camera.width), 640)
    world.visual.global_.offheight = max(int(cfg.camera.height), 480)
    # 다중 샘플링을 켜면 경계 픽셀에서 세그멘테이션 id와 뎁스가 섞여 틀린 값이 나온다.
    world.visual.quality.offsamples = 0
    body = world.worldbody
    box_type, plane_type = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE

    surface = cfg.surface
    table_z = -float(surface.height_above_table)
    friction = float(surface.friction)
    body.add_geom(name="table", type=plane_type, size=[1.5, 1.5, 0.05], pos=[0, 0, table_z], rgba=[0.55, 0.57, 0.6, 1])
    sx, sy = surface.x_range, surface.y_range
    body.add_geom(
        name="surface",
        type=box_type,
        pos=[sum(sx) / 2.0, sum(sy) / 2.0, -float(surface.thickness) / 2.0],
        size=[(sx[1] - sx[0]) / 2.0, (sy[1] - sy[0]) / 2.0, float(surface.thickness) / 2.0],
        friction=[friction, 0.005, 0.0001],
        rgba=[0.16, 0.17, 0.19, 1],
    )
    body.add_light(pos=[0.0, 0.0, 1.5], diffuse=[0.8, 0.8, 0.8])
    body.add_light(pos=[0.4, -0.4, 1.2], diffuse=[0.3, 0.3, 0.3])

    # 표시만 하는 구역들 (충돌 없음)
    def marker(name, x_range, y_range, rgba):
        body.add_geom(
            name=name,
            type=box_type,
            pos=[sum(x_range) / 2.0, sum(y_range) / 2.0, 0.0002],
            size=[(x_range[1] - x_range[0]) / 2.0, (y_range[1] - y_range[0]) / 2.0, 0.0002],
            contype=0,
            conaffinity=0,
            rgba=rgba,
        )

    marker("work_zone", cfg.work_zone.x_range, cfg.work_zone.y_range, [0.25, 0.27, 0.32, 1])
    slot = cfg.scan_slot
    slot_x = [slot.center[0] - slot.size[0] / 2.0, slot.center[0] + slot.size[0] / 2.0]
    slot_y = [slot.center[1] - slot.size[1] / 2.0, slot.center[1] + slot.size[1] / 2.0]
    marker("scan_slot", slot_x, slot_y, [0.1, 0.45, 0.25, 1])

    # 격리 트레이: 탁자 위에 받침을 두어 작업면과 같은 높이로 맞춘다. 낮은 벽이 있다.
    tray = cfg.isolation_tray
    tx, ty = float(tray.center[0]), float(tray.center[1])
    thx, thy = float(tray.size[0]) / 2.0, float(tray.size[1]) / 2.0
    body.add_geom(
        name="tray_floor",
        type=box_type,
        pos=[tx, ty, table_z / 2.0],
        size=[thx, thy, -table_z / 2.0],
        friction=[friction, 0.005, 0.0001],
        rgba=[0.5, 0.2, 0.2, 1],
    )
    wall_h, wall_t = float(tray.wall_height) / 2.0, 0.003
    for index, (dx, dy, hx, hy) in enumerate(
        ((thx + wall_t, 0, wall_t, thy), (-thx - wall_t, 0, wall_t, thy), (0, thy + wall_t, thx, wall_t), (0, -thy - wall_t, thx, wall_t))
    ):
        body.add_geom(
            name=f"tray_wall{index}",
            type=box_type,
            pos=[tx + dx, ty + dy, wall_h],
            size=[hx, hy, wall_h],
            rgba=[0.6, 0.25, 0.25, 1],
        )

    # 상단 카메라. 기본 방향이 아래(-z)이고 영상의 오른쪽이 +x, 위쪽이 +y다.
    cam = cfg.camera
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(float(cam.hfov)) / 2.0) * cam.height / cam.width))
    body.add_camera(name=str(cam.name), pos=list(cam.position), fovy=vfov)
    body.add_camera(name="overview", pos=[0.52, -0.50, 0.42], xyaxes=[0.7, 0.7, 0, -0.38, 0.38, 0.84])

    # 두 팔과 받침
    frames = _site_to_body_frames()
    info = SceneInfo(boxes=list(boxes), camera=str(cam.name))
    for arm in ARM_NAMES:
        arm_cfg = cfg.arms[arm]
        pos = [float(v) for v in arm_cfg.base_pos]
        prefix = f"{arm}_"
        pedestal_half = (pos[2] - table_z) / 2.0
        body.add_geom(
            name=f"{arm}_pedestal",
            type=box_type,
            pos=[pos[0], pos[1], table_z + pedestal_half],
            size=[0.06, 0.06, pedestal_half],
            contype=0,
            conaffinity=0,
            rgba=[0.35, 0.35, 0.38, 1],
        )
        frame = body.add_frame(pos=pos, quat=yaw_to_quat(math.radians(float(arm_cfg.base_yaw))))
        world.attach(_prepare_arm(cfg, arm, frames), prefix=prefix, frame=frame)
        info.arm_prefix[arm] = prefix

    # 박스. 바코드 면은 색이 다른 얇은 판으로 표시한다(충돌 없음).
    box_friction = [float(cfg.boxes.friction), 0.005, 0.0001]
    coverage = float(cfg.boxes.barcode_coverage)
    for box in boxes:
        box_body = body.add_body(name=box.name, pos=list(box.pos), quat=list(box.quat))
        box_body.add_freejoint(name=f"{box.name}_joint")
        half = np.array(box.size) / 2.0
        box_body.add_geom(
            name=f"{box.name}_geom", type=box_type, size=half, mass=box.mass, friction=box_friction, rgba=list(box.rgba)
        )
        normal = np.array(BARCODE_AXES[box.barcode_face])
        axis = int(np.argmax(np.abs(normal)))
        plate_half = half * coverage
        plate_half[axis] = 0.0003
        box_body.add_geom(
            name=f"{box.name}_barcode",
            type=box_type,
            pos=normal * (half[axis] + 0.0002),
            size=plate_half,
            contype=0,
            conaffinity=0,
            mass=0.0,
            rgba=[0.97, 0.97, 0.97, 1],
        )
        info.box_body[box.id] = box.name
        info.box_geom[box.id] = f"{box.name}_geom"
        info.barcode_geom[box.id] = f"{box.name}_barcode"

    model = world.compile()
    return model, info


def box_at(
    box_id: int,
    size: tuple[float, float, float],
    x: float,
    y: float,
    yaw: float = 0.0,
    z_bottom: float = 0.0,
    barcode_face: str = "top",
    mass: float = 0.06,
    flipped: bool = False,
) -> BoxSpec:
    """손으로 장면을 만들 때 쓰는 박스. `flipped`면 위아래를 뒤집어 놓는다."""
    quat = yaw_to_quat(yaw)
    if flipped:  # x축 둘레로 180도 돌린 뒤 yaw를 적용한다
        w, z = quat[0], quat[3]
        quat = np.array([0.0, w, z, 0.0])
    return BoxSpec(
        id=box_id,
        size=tuple(float(v) for v in size),
        mass=mass,
        pos=(float(x), float(y), float(z_bottom) + size[2] / 2.0 + 0.001),
        quat=tuple(float(v) for v in quat),
        barcode_face=barcode_face,
    )


def generate_single(cfg: Config, seed: int, barcode_face: str = "top") -> list[BoxSpec]:
    """드러난 단일 박스 하나. 작업 구역 안의 무작위 위치·회전 (Core 1단계의 투입 조건)."""
    rng = np.random.default_rng([101, int(seed)])
    size, mass, rgba = _random_box(rng, cfg)
    zone_x, zone_y = cfg.work_zone.x_range, cfg.work_zone.y_range
    half = np.array(size[:2]) / 2.0
    while True:
        yaw = float(rng.uniform(-math.pi, math.pi))
        center = np.array([rng.uniform(*zone_x), rng.uniform(*zone_y)])
        if rect_inside_range(center, half, yaw, zone_x, zone_y, margin=0.003):
            break
    return [
        BoxSpec(
            id=0,
            size=size,
            mass=mass,
            pos=(float(center[0]), float(center[1]), size[2] / 2.0 + 0.001),
            quat=tuple(float(v) for v in yaw_to_quat(yaw)),
            barcode_face=barcode_face,
            rgba=rgba,
        )
    ]
