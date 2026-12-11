"""OmniScan-Flow 작업 셀 배치 확인용 장면 (Isaac Sim 6.2).

실행 (Windows):  C:\\isaacsim\\python.bat sim_isaac\\workcell_scene.py --headless --capture
실행 (Ubuntu) :  ~/isaacsim/python.sh sim_isaac/workcell_scene.py

옵션
  --headless   창 없이 실행
  --capture    카메라 4대와 전체 모습을 sim_isaac/out 에 저장
  --xray       박스 겉면 대신 테두리만 그려 속 물건을 보이게 함
옵션 없이 실행하면 창이 열리고, 창을 닫을 때까지 시뮬레이션이 돈다.
속 물건의 종류, 무게, 고정 여부는 workcell.yaml의 content에서 정한다.
밀기·뒤집기 시험은 box_motion_test.py에 있다.

로봇팔은 간이 모형이다. 원은 표준 SO-101이 위에서 수직으로 잡을 수 있는 범위(계산값)를 뜻한다.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--capture", action="store_true")
parser.add_argument("--xray", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# Omniverse 모듈은 SimulationApp을 만든 뒤에만 불러올 수 있다
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
import omni.usd
import yaml
from isaacsim.core.experimental.prims import RigidPrim
from PIL import Image
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from box_model import Content, box_mass_properties, box_mesh, content_inertia, make_atlas, sample_content

OUT = HERE / "out"
PHYSICS_HZ = 480  # 240보다 박스 안에서 속 물건이 떨리는 폭이 대체로 작았다
SETTLE_STEPS = 120
COLLIDER_GRID = (8, 4)  # 박스 충돌 모양을 길이, 폭 방향으로 나누는 칸 수
# 표준 SO-101 공식 URDF로 계산한 값: 손끝 높이 40mm에서 수직으로 잡을 수 있는 거리 (mm)
REACH_VERTICAL = (54, 263)
PAN_LIMIT = 110  # 어깨가 정면에서 좌우로 돌 수 있는 각도 (deg)


def mm(*v: float) -> tuple[float, ...]:
    return tuple(x / 1000.0 for x in v)


class Scene:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.z0 = cfg["plane_height"]
        stage_utils.create_new_stage()
        self.stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        physics = UsdPhysics.Scene.Define(self.stage, "/World/Physics")
        px = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
        px.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
        # 얇은 벽을 뚫고 나가지 않게 하는 CCD는 CPU 물리에서만 동작한다
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("MBP")
        px.CreateEnableCCDAttr(True)
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Dome")
        dome.CreateIntensityAttr(450)
        key = UsdLux.DistantLight.Define(self.stage, "/World/Key")
        key.CreateIntensityAttr(900)
        key.CreateAngleAttr(4)
        UsdGeom.XformCommonAPI(key).SetRotate((35, 20, 0))
        b, c = cfg["box"], cfg["content"]
        self.friction = self._physics_material("surface", b["friction_static"], b["friction_dynamic"], 0.0)
        self.content_friction = self._physics_material("content", c["friction"], c["friction"], c["restitution"])

    def _physics_material(self, name: str, static: float, dynamic: float, restitution: float) -> UsdShade.Material:
        mat = UsdShade.Material.Define(self.stage, f"/World/Materials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(restitution)
        return mat

    def _bind_friction(self, prim, material: UsdShade.Material | None = None) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material or self.friction, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def block(self, path: str, center_mm, size_mm, color, yaw: float = 0.0, collide: bool = True):
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        api = UsdGeom.XformCommonAPI(cube)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, 0, yaw))
        api.SetScale(mm(*size_mm))
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            self._bind_friction(cube.GetPrim())
        return cube

    def cylinder(self, path: str, center_mm, radius: float, height: float, color, collide: bool = True):
        c = UsdGeom.Cylinder.Define(self.stage, path)
        c.CreateRadiusAttr(radius / 1000)
        c.CreateHeightAttr(height / 1000)
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdGeom.XformCommonAPI(c).SetTranslate(mm(*center_mm))
        if collide:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            self._bind_friction(c.GetPrim())

    def ring(self, path: str, center_mm, radius: float, color) -> None:
        n = 72
        pts = [
            Gf.Vec3f(*mm(center_mm[0] + radius * math.cos(a), center_mm[1] + radius * math.sin(a), center_mm[2]))
            for a in np.linspace(0, 2 * math.pi, n + 1)
        ]
        curve = UsdGeom.BasisCurves.Define(self.stage, path)
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([n + 1])
        curve.CreatePointsAttr(pts)
        curve.CreateWidthsAttr([0.003])
        curve.SetWidthsInterpolation("constant")
        curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def box(self, path: str, product: int, center_mm, yaw: float, barcode: str, content: Content | None,
            loose: bool = False, xray: bool = False) -> str:
        """박스 하나. loose면 속이 빈 껍데기와 속 물건을 따로 만들어 속에서 실제로 움직이게 한다."""
        b = self.cfg["box"]
        root = UsdGeom.Xform.Define(self.stage, path)
        api = UsdGeom.XformCommonAPI(root)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, 0, yaw))
        if xray:
            self._box_edges(path)
        else:
            self._box_surface(path, product, barcode)

        if loose and content:
            self._shell_colliders(path)
            self._rigid_body(root.GetPrim(), box_mass_properties(b["size"], b["wall"], b["shell_mass"], None))
            self._loose_content(f"{path}_content", content, center_mm, yaw)
        else:
            self._solid_colliders(path)
            self._rigid_body(root.GetPrim(), box_mass_properties(b["size"], b["wall"], b["shell_mass"], content))
            if content and xray:
                self._content_shape(f"{path}/content", content, content.offset_mm)
        return path

    def _rigid_body(self, prim, p) -> None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(p.mass_kg)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, p.com_m)))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, p.inertia_kgm2)))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, p.axes_wxyz)))
        self._contact_solver(prim)

    def _contact_solver(self, prim) -> None:
        # 가벼운 껍데기 안에 무거운 물건이 든 조합이라 반복 계산을 늘린다
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        body.CreateEnableCCDAttr(True)

    def _content_shape(self, path: str, content: Content, center_mm, yaw: float = 0.0):
        if content.shape == "ball":
            geom = UsdGeom.Sphere.Define(self.stage, path)
            geom.CreateRadiusAttr(content.size_mm[0] / 2000)
        else:
            geom = UsdGeom.Cube.Define(self.stage, path)
            geom.CreateSizeAttr(1.0)
        api = UsdGeom.XformCommonAPI(geom)
        api.SetTranslate(mm(*center_mm))
        api.SetRotate((0, 0, yaw))
        if content.shape == "box":
            api.SetScale(mm(*content.size_mm))
        geom.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.45, 0.85)])
        return geom

    def _loose_content(self, path: str, content: Content, box_center_mm, yaw: float) -> None:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ox, oy, oz = content.offset_mm
        world = (box_center_mm[0] + c * ox - s * oy, box_center_mm[1] + s * ox + c * oy, box_center_mm[2] + oz)
        prim = self._content_shape(path, content, world, yaw).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        self._bind_friction(prim, self.content_friction)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(content.mass_g / 1000)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, np.diag(content_inertia(content)))))
        self._contact_solver(prim)
        if content.shape == "ball":
            PhysxSchema.PhysxRigidBodyAPI(prim).CreateAngularDampingAttr(self.cfg["content"]["ball_damping"])

    def _box_surface(self, path: str, product: int, barcode: str) -> None:
        size = self.cfg["box"]["size"]
        atlas, uv = make_atlas(product, size, barcode)
        tex = OUT / "textures" / f"product{product}_{barcode}.png"
        tex.parent.mkdir(parents=True, exist_ok=True)
        atlas.save(tex)
        pts, sts = box_mesh(size, uv)
        mesh = UsdGeom.Mesh.Define(self.stage, f"{path}/visual")
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(list(range(24)))
        mesh.CreateSubdivisionSchemeAttr("none")
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(*s) for s in sts])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._print_material(tex))

    def _box_edges(self, path: str) -> None:
        half = np.asarray(self.cfg["box"]["size"], float) / 2000
        pts = []
        for axis in range(3):
            for a in (-1, 1):
                for b in (-1, 1):
                    for end in (-1, 1):
                        corner = np.array([a, b], float)
                        pts.append(Gf.Vec3f(*map(float, np.insert(corner, axis, end) * half)))
        curve = UsdGeom.BasisCurves.Define(self.stage, f"{path}/edges")
        curve.CreateTypeAttr("linear")
        curve.CreateCurveVertexCountsAttr([2] * 12)
        curve.CreatePointsAttr(pts)
        curve.CreateWidthsAttr([0.0015])
        curve.SetWidthsInterpolation("constant")
        curve.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.1, 0.1)])

    def _collider(self, path: str, center_mm, size_mm) -> None:
        col = UsdGeom.Cube.Define(self.stage, path)
        col.CreateSizeAttr(1.0)
        col.CreatePurposeAttr("guide")  # 화면에는 보이지 않게
        api = UsdGeom.XformCommonAPI(col)
        api.SetTranslate(mm(*center_mm))
        api.SetScale(mm(*size_mm))
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        self._bind_friction(col.GetPrim())

    def _tiles(self, path: str, name: str, z_mm: float, thickness: float) -> None:
        """충돌 모양을 여러 칸의 직육면체로 나눈다.

        PhysX는 접촉면 하나의 마찰을 뭉뚱그려 계산한다. 직육면체 하나로 두면 속 물건이 쏠려도
        밀 때 박스가 돌지 않아서, 칸마다 자기가 받는 무게만큼 마찰을 받게 한다.
        """
        length, width, _ = self.cfg["box"]["size"]
        nx, ny = COLLIDER_GRID
        for i in range(nx):
            for j in range(ny):
                center = (length * ((i + 0.5) / nx - 0.5), width * ((j + 0.5) / ny - 0.5), z_mm)
                self._collider(f"{path}/{name}_{i}_{j}", center, (length / nx, width / ny, thickness))

    def _solid_colliders(self, path: str) -> None:
        self._tiles(path, "collider", 0.0, self.cfg["box"]["size"][2])

    def _shell_colliders(self, path: str) -> None:
        """속이 빈 껍데기. 위아래 면은 칸으로 나누고 옆면 넷은 한 장씩 둔다."""
        (length, width, height), wall = self.cfg["box"]["size"], self.cfg["box"]["wall"]
        z = (height - wall) / 2
        self._tiles(path, "bottom", -z, wall)
        self._tiles(path, "top", z, wall)
        for k, sign in enumerate((-1, 1)):
            self._collider(f"{path}/end{k}", (sign * (length - wall) / 2, 0, 0), (wall, width, height - 2 * wall))
            self._collider(f"{path}/side{k}", (0, sign * (width - wall) / 2, 0), (length - 2 * wall, wall, height - 2 * wall))

    def _print_material(self, tex: Path) -> UsdShade.Material:
        path = f"/World/Materials/{tex.stem}"
        if self.stage.GetPrimAtPath(path):
            return UsdShade.Material(self.stage.GetPrimAtPath(path))
        mat = UsdShade.Material.Define(self.stage, path)
        surf = UsdShade.Shader.Define(self.stage, f"{path}/surface")
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)  # 무광 라벨
        img = UsdShade.Shader.Define(self.stage, f"{path}/texture")
        img.CreateIdAttr("UsdUVTexture")
        img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex.as_posix())
        img.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        reader = UsdShade.Shader.Define(self.stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        img.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            img.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        return mat

    def camera(self, name: str, eye_mm, target_mm, hfov: float, res, up=(0, 0, 1)) -> str:
        path = f"/World/Cameras/{name}"
        cam = UsdGeom.Camera.Define(self.stage, path)
        aperture = 20.955
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(aperture * res[1] / res[0])
        cam.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(hfov / 2))))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*mm(*eye_mm)), Gf.Vec3d(*mm(*target_mm)), Gf.Vec3d(*up))
        UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())
        return path


def build_workcell(cfg: dict) -> tuple[Scene, dict[str, tuple[str, list]], list[str]]:
    s = Scene(cfg)
    z0, box_h = cfg["plane_height"], cfg["box"]["size"][2]
    gray, dark, blue = (0.75, 0.75, 0.73), (0.12, 0.12, 0.13), (0.25, 0.4, 0.6)
    s.block("/World/Desk", (120, 0, -10), (1200, 900, 20), gray)

    tw, td = cfg["tray"]["size"]
    wh, wt = cfg["tray"]["wall_height"], cfg["tray"]["wall_thickness"]
    s.block("/World/Tray/floor", (0, 0, z0 / 2), (tw + 2 * wt, td + 2 * wt, z0), (0.88, 0.88, 0.86))
    for i, (x, y, sx, sy) in enumerate(
        [(0, td / 2 + wt / 2, tw + 2 * wt, wt), (0, -td / 2 - wt / 2, tw + 2 * wt, wt),
         (tw / 2 + wt / 2, 0, wt, td), (-tw / 2 - wt / 2, 0, wt, td)]
    ):
        s.block(f"/World/Tray/wall{i}", (x, y, z0 + wh / 2), (sx, sy, wh), blue)

    belt = cfg["belt"]
    cube = s.block(
        "/World/Belt", (belt["start_x"] + belt["length"] / 2, 0, z0 / 2), (belt["length"], belt["width"], z0), dark
    )
    rb = UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    rb.CreateKinematicEnabledAttr(True)
    vel = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(cube.GetPrim())
    vel.CreateSurfaceVelocityEnabledAttr(False)  # 배치 확인에서는 벨트를 멈춰 둔다
    vel.CreateSurfaceVelocityLocalSpaceAttr(False)
    vel.CreateSurfaceVelocityAttr(Gf.Vec3f(belt["speed"] / 1000, 0, 0))
    iso = cfg["isolation"]
    for tray in iso["trays"]:
        s.block(f"/World/Isolation/{tray['name']}", (*tray["xy"], z0 / 2), (*iso["size"], z0), (0.8, 0.55, 0.5))

    for name, color in (("arm1", (0.95, 0.75, 0.1)), ("arm2", (0.9, 0.35, 0.2))):
        ax, ay = cfg[name]["axis_xy"]
        s.block(f"/World/{name}/riser", (ax, ay, z0 / 2), (90, 90, z0), gray)
        s.cylinder(f"/World/{name}/base", (ax, ay, z0 + 58), 28, 116, color)  # 어깨 높이 약 116mm
        s.ring(f"/World/{name}/near", (ax, ay, z0 + 2), REACH_VERTICAL[0], color)
        s.ring(f"/World/{name}/far", (ax, ay, z0 + 2), REACH_VERTICAL[1], color)

    tt = cfg["turntable"]
    tx, ty = tt["center_xy"]
    stand = tt["diameter"] + 10
    s.block("/World/TurntableStand", (tx, ty, z0 / 2 - tt["height"] / 2), (stand, stand, z0 - tt["height"]), gray)
    s.cylinder("/World/Turntable", (tx, ty, z0 - tt["height"] / 2), tt["diameter"] / 2, tt["height"], (0.95, 0.95, 0.95))

    motion = cfg["content"]["motion"]
    if motion not in ("fixed", "loose"):
        raise ValueError(f"content.motion은 fixed 또는 loose여야 한다: {motion}")
    rng = np.random.default_rng(cfg["content"]["seed"])
    sb, tb = cfg["slot_box"], cfg["table_box"]
    sx, sy = cfg["scan_slot_xy"]
    z_rest = z0 + box_h / 2 + 1
    placed = [(f"pile{i}", b, (*b["xy"], z_rest + b["layer"] * box_h)) for i, b in enumerate(cfg["pile"])]
    placed += [("slot", sb, (sx, sy, z_rest)), ("table", tb, (tx, ty, z_rest))]
    boxes = []
    for name, b, center in placed:
        content = sample_content(rng, cfg["box"], cfg["content"])
        boxes.append(s.box(f"/World/Boxes/{name}", b["product"], center, b["yaw"], b["barcode"], content, motion == "loose", args.xray))
        shape = "공" if content.shape == "ball" else "네모"
        size = "x".join(f"{v:.0f}" for v in content.size_mm[: 1 if content.shape == "ball" else 3])
        print(f"[내용물] {name}: {shape} {size}mm {content.mass_g:.0f}g ({motion})", flush=True)

    c = cfg["cameras"]
    cams = {}
    top, side, scan, ins = c["top"], c["side"], c["scan"], c["inspect"]
    cams["top"] = (s.camera("top", (0, 0, z0 + top["distance"]), (0, 0, z0), top["hfov"], top["resolution"], (0, 1, 0)), top["resolution"])
    e = math.radians(side["elevation"])
    cams["side"] = (
        s.camera("side", (-side["distance"] * math.cos(e), 0, z0 + side["distance"] * math.sin(e)), (0, 0, z0), side["hfov"], side["resolution"]),
        side["resolution"],
    )
    e = math.radians(scan["elevation"])
    face = z0 + box_h  # 박스 윗면
    cams["scan"] = (
        s.camera("scan", (sx + scan["distance"] * math.cos(e), sy, face + scan["distance"] * math.sin(e)), (sx, sy, face), scan["hfov"], scan["resolution"]),
        scan["resolution"],
    )
    e = math.radians(ins["elevation"])
    mid = z0 + box_h / 2
    cams["inspect"] = (
        s.camera("inspect", (tx - ins["distance"] * math.cos(e), ty, mid + ins["distance"] * math.sin(e)), (tx, ty, mid), ins["hfov"], ins["resolution"]),
        ins["resolution"],
    )
    cams["overview"] = (s.camera("overview", (330, -820, 700), (110, 0, 40), 50, (1280, 720)), [1280, 720])
    return s, cams, boxes


def print_reach(cfg: dict) -> None:
    """작업 위치가 로봇이 닿는 거리 안인지 표로 출력. 표준 SO-101 계산값 기준, 충돌은 보지 않는다."""
    common = {"트레이 중심": (0, 0), "스캔 슬롯": cfg["scan_slot_xy"], "턴테이블": cfg["turntable"]["center_xy"]}
    isolation = {f"격리 {t['name']}": t["xy"] for t in cfg["isolation"]["trays"]}
    lo, hi = REACH_VERTICAL
    for arm, targets in (("arm1", common), ("arm2", common | isolation)):
        ax, ay = cfg[arm]["axis_xy"]
        for name, (x, y) in targets.items():
            d = math.hypot(x - ax, y - ay)
            pan = (math.degrees(math.atan2(y - ay, x - ax)) - cfg[arm]["facing"] + 180) % 360 - 180
            ok = lo <= d <= hi and abs(pan) <= PAN_LIMIT
            print(f"[도달] {arm} → {name}: {d:.0f}mm (범위 {lo}~{hi}), 어깨 {pan:+.0f}도 (±{PAN_LIMIT}) {'OK' if ok else '벗어남'}", flush=True)


def step(n: int) -> None:
    for _ in range(n):
        simulation_app.update()


def capture(cams: dict[str, tuple[str, list]]) -> None:
    """VRAM을 아끼려고 카메라를 한 대씩 켜서 저장한다."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, res) in cams.items():
        rp = rep.create.render_product(path, tuple(res))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(rp)
        depth = None
        if name == "top":
            depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            depth.attach(rp)
        rep.orchestrator.step(rt_subframes=32, delta_time=0.0)
        data = np.asarray(rgb.get_data())
        if data.size == 0:
            raise RuntimeError(f"{name} 카메라 영상이 비어 있다")
        Image.fromarray(data[..., :3]).save(OUT / f"{name}.png")
        if depth is not None:
            d = np.asarray(depth.get_data(), dtype=np.float32)  # m, 잡음 없는 이상적인 깊이
            np.save(OUT / "top_depth_m.npy", d)
            valid = d[np.isfinite(d)]
            lo, hi = np.percentile(valid, [0.5, 99.5])
            Image.fromarray((255 * (1 - np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1))).astype(np.uint8)).save(OUT / "top_depth.png")
            depth.detach()
        rgb.detach()
        rp.destroy()
        print(f"[저장] {name}.png {res[0]}x{res[1]}", flush=True)


def look_through(camera_path: str) -> None:
    """열린 창의 시점을 장면 카메라로 맞춘다. 창이 있을 때만 쓸 수 있다."""
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().camera_path = camera_path


def main() -> None:
    cfg = yaml.safe_load((HERE / "workcell.yaml").read_text(encoding="utf-8"))
    _, cams, boxes = build_workcell(cfg)
    print_reach(cfg)
    app_utils.play()
    step(SETTLE_STEPS)
    pos = np.asarray(RigidPrim(paths=boxes).get_world_poses()[0].numpy()) * 1000
    for path, p in zip(boxes, pos):
        print(f"[박스] {path.split('/')[-1]}: x{p[0]:.0f} y{p[1]:.0f} 바닥에서 중심 높이 {p[2] - cfg['plane_height']:.0f}mm", flush=True)
    if args.capture:
        capture(cams)
    if not args.headless:
        look_through(cams["overview"][0])
        while simulation_app.is_running():
            simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
