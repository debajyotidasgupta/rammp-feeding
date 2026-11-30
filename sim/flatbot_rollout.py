"""Closed-loop MuJoCo physics rollouts, GPU EGL video renderer, and operating-envelope sweep for flatbot.

Uses ramms-sim's exact Kinova Gen3 + articulated Robotiq 2F-85 MJCF (gen3_2f85_fixed.xml) spliced onto
flatbot's 30-deg forward mount + 14 mm Kinova sensor puck (verified to 0.01 mm against tests/arm_flatbot.urdf),
flatbot's 31 MEBot wheelchair collision boxes, and dynamic rigid bodies for:
  1. fork_pick    -- closed 2F-85 fingers enter hollow 24x58 mm fork block in black-box top holder, open outward
                     against inner walls to grip, lift 70 mm straight out, lower back into holder, close & retract
  2. feeding_bite -- 14.5 in picked fork: home -> 22-deg overlook -> over -> plunge -> -90 deg late scoop -> lift
                     -> deliver -> mouth approach -> hold -> retract -> home
  3. drinking     -- empty 2F-85 gripper: drink_gaze -> above_pre -> pre -> inside_bottom -> inside_top -> open
                     inside mug handle -> lift -> drink_hold -> drink_deliver -> put_down
  4. compare      -- side-by-side visual + clearance audit of real snorlax 2026-11-13 poses vs 0.7.1 certified poses
  5. sweep        -- parallel domain-randomization sweep over table_z = 0.229..0.295 m, bowl (x, y), holder/mouth jitter
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rammp_feeding.certify import (  # noqa: E402
    CUROBO_MARGIN_DEG,
    SiteSpec,
    WorldCollider,
    _down_R,
    certify_fork_holder,
    certify_overlook,
    margin_deg,
    steered,
)
from rammp_feeding.geometry import matrix_quat, quat_matrix, rot, rpy_matrix  # noqa: E402
from rammp_feeding.kinematics import Chain  # noqa: E402

DOWN = np.array([0.0, 0.0, -1.0])
# Real Robotiq 2F-85 pad tip in arm_tool_frame when closed (measured from gen3_2f85_fixed.xml: pad1 z=0.0441 + 0.011)
MJ_CLOSED_FINGERTIP_Z = 0.055


def _fmt(vals) -> str:
    return " ".join("%.6f" % float(v) for v in vals)


def _mj_quat_wxyz(R: np.ndarray) -> str:
    qx, qy, qz, qw = matrix_quat(R)
    return _fmt([qw, qx, qy, qz])


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


# ------------------------------------------------------------------ dynamic MJCF builder
def _mebot_layer_geoms(curobo_dir: Path) -> list[str]:
    colors = {
        "platform": "0.24 0.27 0.32 1",
        "seat": "0.18 0.24 0.36 1",
        "person": "0.82 0.65 0.52 0.32",
        "floor": "0.88 0.88 0.90 1",
    }
    lines: list[str] = []
    for name in ("platform", "seat", "person", "floor"):
        p = Path(curobo_dir) / f"layer_mebot_{name}.yaml"
        if not p.exists():
            continue
        data = yaml.safe_load(p.read_text()) or {}
        rgba = colors[name]
        for o in data.get("obstacles") or []:
            pos = o["position"]
            half = [float(v) / 2.0 for v in o["dims"]]
            rpy = o.get("rpy_deg", [0.0, 0.0, 0.0])
            R = rpy_matrix(*np.radians(rpy))
            # person collision boxes stay active (contype=1 conaffinity=1) in group=3 so our sculpted seated human
            # with a real face renders cleanly without translucent brown boxes obstructing the wrist camera
            grp = ' group="3"' if name == "person" else ""
            lines.append(
                '    <geom name="mebot_%s_%s"%s type="box" pos="%s" quat="%s" size="%s" rgba="%s" contype="1" conaffinity="1"/>'
                % (name, o["name"], grp, _fmt(pos), _mj_quat_wxyz(R), _fmt(half), rgba)
            )
    return lines


def _oak_camera_geoms(curobo_dir: Path) -> list[tuple[list[float], float]]:
    """Extract OAK-D Pro wrist camera collision spheres from flatbot/curobo/robot.yaml (in 2f85_base_mount frame)."""
    p = Path(curobo_dir) / "robot.yaml"
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text()) or {}
    sps = (data.get("robot_cfg", {}).get("kinematics", {}).get("collision_spheres") or {}).get(
        "arm_robotiq_85_base_link", []
    )
    # Only the protruding OAK-D Pro bracket spheres (y > 0.04 in arm_robotiq_85_base_link)
    return [(s["center"], float(s["radius"])) for s in sps if s["center"][1] > 0.04]


def build_dynamic_mjcf(
    scenario: str,
    out_xml: Path,
    ramms_sim_dir: Path,
    curobo_dir: Path,
    spec: SiteSpec,
    *,
    mug_pos: tuple[float, float] = (0.52, -0.05),
) -> Path:
    """Build a dynamic flatbot MuJoCo MJCF for scenario in {'fork_pick', 'feeding_bite', 'drinking', 'compare'}."""
    arm_xml = Path(ramms_sim_dir) / "mujoco" / "gen3_2f85" / "gen3_2f85_fixed.xml"
    arm = ET.parse(arm_xml).getroot()
    for el in arm.iter("mesh"):
        if "file" in el.attrib:
            el.set("file", str((arm_xml.parent / el.attrib["file"]).resolve()))

    # Tilt base_link +30 deg about Y (flatbot mount.yaml: rpy_deg [0, 30, 0])
    base = arm.find("worldbody/body")
    assert base is not None
    R30 = rpy_matrix(0.0, math.radians(30.0), 0.0)
    base.set("quat", _mj_quat_wxyz(R30))

    # Boost pad friction & grip force while preserving exact 0..0.80 rad stroke (gainprm / -biasprm[1] * 255 = 0.80)
    for act in arm.iter("general"):
        if act.get("name") == "2f85_fingers_actuator":
            act.set("forcerange", "-25 25")
            act.set("gainprm", "0.627451")
            act.set("biasprm", "0 -200 -20")
    for el in arm.iter("default"):
        if el.get("class") in ("2f85_pad_box1", "2f85_pad_box2"):
            for g in el.findall("geom"):
                g.set("friction", "2.2 0.03 0.01")
                g.set("solimp", "0.95 0.99 0.001")
                g.set("solref", "0.004 1")

    attach_rigid_fork = scenario in ("feeding_bite", "compare")
    cam_spheres = _oak_camera_geoms(curobo_dir)
    cad_dir = ROOT / "sim" / "assets" / "cad"
    has_cad = (cad_dir / "cup_body_upright.stl").exists() and (cad_dir / "fork_handle_top_m.stl").exists()
    extra_assets: list[str] = []
    if has_cad:
        extra_assets = [
            f'    <mesh name="cad_cup_body" file="{(cad_dir / "cup_body_upright.stl").resolve()}"/>',
            f'    <mesh name="cad_cup_holder" file="{(cad_dir / "cup_holder_upright.stl").resolve()}"/>',
            f'    <mesh name="cad_cup_bracket" file="{(cad_dir / "cup_straw_bracket_upright.stl").resolve()}"/>',
            f'    <mesh name="cad_fork_top" file="{(cad_dir / "fork_handle_top_m.stl").resolve()}"/>',
            f'    <mesh name="cad_gripper_tip" file="{(cad_dir / "gripper_tip.stl").resolve()}"/>',
        ]
        if (cad_dir / "human_face_closed.png").exists() and (cad_dir / "human_face_open.png").exists():
            extra_assets += [
                f'    <texture name="tex_face_closed" type="2d" file="{(cad_dir / "human_face_closed.png").resolve()}"/>',
                f'    <texture name="tex_face_open" type="2d" file="{(cad_dir / "human_face_open.png").resolve()}"/>',
                '    <material name="mat_face_closed" texture="tex_face_closed" specular="0.05" shininess="0.1" reflectance="0.0"/>',
                '    <material name="mat_face_open" texture="tex_face_open" specular="0.05" shininess="0.1" reflectance="0.0"/>',
            ]
        if (cad_dir / "strawberry_body.obj").exists() and (cad_dir / "strawberry_skin.png").exists():
            extra_assets += [
                f'    <mesh name="cad_strawberry_body" file="{(cad_dir / "strawberry_body.obj").resolve()}"/>',
                f'    <mesh name="cad_strawberry_calyx" file="{(cad_dir / "strawberry_calyx.obj").resolve()}"/>',
                f'    <texture name="tex_strawberry" type="2d" file="{(cad_dir / "strawberry_skin.png").resolve()}"/>',
                '    <material name="mat_strawberry" texture="tex_strawberry" specular="0.45" shininess="0.55" reflectance="0.05"/>',
            ]
        # Replace stock 2F-85 visual pads with the real custom Solid_Gripper_Tip_(2).stp (54 mm long,
        # outer trapezoidal locking bumps oriented OUTWARD along +Y_pad via Rz(-90 deg) = quat 0.707107 0 0 -0.707107,
        # flat inner faces facing each other along -Y_pad). Also add a matching fingertip collision box on the bump.
        for b in arm.iter("body"):
            if b.get("name") in ("2f85_right_silicone_pad", "2f85_left_silicone_pad"):
                for g in list(b.findall("geom")):
                    b.remove(g)
            if b.get("name") in ("2f85_right_pad", "2f85_left_pad"):
                for g in list(b.findall("geom")):
                    if g.get("mesh") == "2f85_pad":
                        b.remove(g)
                ET.SubElement(
                    b,
                    "geom",
                    name=b.get("name") + "_grooved_tip",
                    type="mesh",
                    mesh="cad_gripper_tip",
                    pos="0 0.0055 0.000",
                    quat="0.707107 0 0 -0.707107",
                    rgba="0.24 0.27 0.32 1",
                    contype="0",
                    conaffinity="0",
                )
                ET.SubElement(
                    b,
                    "geom",
                    name=b.get("name") + "_tip_col",
                    type="box",
                    group="3",
                    pos="0 0.008 0.037",
                    size="0.0095 0.0045 0.010",
                    rgba="0.9 0.2 0.2 0.4",
                    friction="2.5 0.05 0.02",
                    solimp="0.98 0.995 0.001",
                    solref="0.004 1",
                    mass="0.008",
                )

    for b in arm.iter("body"):
        if b.get("name") == "2f85_base_mount":
            pos = [float(v) for v in (b.get("pos") or "0 0 0").split()]
            pos[2] -= 0.014  # +14 mm outward for Kinova sensor puck (verified 0.01 mm vs arm_flatbot.urdf)
            b.set("pos", _fmt(pos))
            # Add OAK-D Pro wrist camera housing spheres (group=3: hidden from wrist_camera lens; non-colliding
            # planning envelope so inflated cuRobo spheres don't physically bump the cup handle during insertion)
            for idx, (c, r) in enumerate(cam_spheres):
                ET.SubElement(
                    b,
                    "geom",
                    name=f"oak_cam_sp{idx}",
                    type="sphere",
                    group="3",
                    pos=_fmt([c[0], c[1], c[2] - 0.007]),
                    size=f"{r:.5f}",
                    rgba="0.12 0.12 0.16 1",
                    contype="0",
                    conaffinity="0",
                    mass="0.01",
                )
            # Exact arm_tool_frame (0.113 m along 2f85_base_mount +Z -> 0.01 mm match to URDF arm_tool_frame)
            tf = ET.SubElement(b, "body", name="arm_tool_frame", pos="0 0 0.113")
            ET.SubElement(tf, "site", name="tool_frame", pos="0 0 0", size="0.008", rgba="0.2 0.9 0.2 1")
            R_cam = quat_matrix(spec.cam_quat_xyzw) @ np.diag([1.0, -1.0, -1.0])
            ET.SubElement(
                tf,
                "camera",
                name="wrist_camera",
                pos=_fmt(spec.cam_in_tool_m),
                quat=_mj_quat_wxyz(R_cam),
                fovy="55",
            )
            if attach_rigid_fork:
                tip = spec.tip_in_tool
                ET.SubElement(tf, "site", name="fork_tip", pos=_fmt(tip), size="0.008", rgba="0.98 0.82 0.15 1")
                # Fork handle block held between fingers (real CAD Fork_Handle_Top if available) + slender stainless shaft + tines
                if has_cad:
                    ET.SubElement(
                        tf,
                        "geom",
                        name="fork_handle_held",
                        type="mesh",
                        mesh="cad_fork_top",
                        pos="0 0 0.048",
                        quat="0 1 0 0",
                        rgba="0.14 0.15 0.18 1",
                        contype="0",
                        conaffinity="0",
                        mass="0.02",
                    )
                else:
                    ET.SubElement(
                        tf,
                        "geom",
                        name="fork_handle_held",
                        type="box",
                        pos="0 0 0.032",
                        size="0.022 0.012 0.018",
                        rgba="0.15 0.15 0.18 1",
                        contype="0",
                        conaffinity="0",
                        mass="0.02",
                    )
                ET.SubElement(
                    tf,
                    "geom",
                    name="fork_shaft",
                    type="capsule",
                    fromto=f"0 0 0.05 {_fmt(tip - np.array([0.0, 0.0, 0.025]))}",
                    size="0.004",
                    rgba="0.82 0.85 0.90 1",
                    contype="1",
                    conaffinity="1",
                    mass="0.02",
                )
                # 3 fork tines
                for dx in (-0.008, 0.0, 0.008):
                    t0 = tip - np.array([dx, 0.0, 0.028])
                    t1 = tip - np.array([dx, 0.0, 0.0])
                    ET.SubElement(
                        tf,
                        "geom",
                        name=f"fork_tine_{int(round(dx * 1000))}",
                        type="capsule",
                        fromto=f"{_fmt(t0)} {_fmt(t1)}",
                        size="0.0018",
                        rgba="0.90 0.92 0.95 1",
                        contype="1",
                        conaffinity="1",
                        mass="0.005",
                    )
            break

    def block(tag: str) -> list[str]:
        out = []
        for parent in arm.findall(tag):
            for ch in list(parent):
                ET.indent(ch, space="  ", level=2)
                out.append("    " + ET.tostring(ch, encoding="unicode").strip())
        return out

    ET.indent(base, space="  ", level=2)

    mebot = _mebot_layer_geoms(curobo_dir)
    scene: list[str] = []

    # Table (wood top)
    tx = [max(spec.table_x[0], 0.15), spec.table_x[1]]
    ty = list(spec.table_y)
    scene.append(
        '    <geom name="table" type="box" pos="%s" size="%s" rgba="0.68 0.52 0.36 1" friction="0.9 0.01 0.005" contype="1" conaffinity="1"/>'
        % (
            _fmt([sum(tx) / 2, sum(ty) / 2, spec.table_z - 0.025]),
            _fmt([(tx[1] - tx[0]) / 2, (ty[1] - ty[0]) / 2, 0.025]),
        )
    )

    # Seated human in the wheelchair facing +X (centered so mouth sits right at spec.mouth = (-0.18, -0.28, 0.58))
    mx_u, my_u, mz_u = (float(v) for v in spec.mouth)
    scene.append('    <site name="user_mouth" pos="%s" size="0.008" rgba="0.95 0.25 0.25 0.65"/>' % _fmt(spec.mouth))
    scene.append('    <body name="human_user" pos="%s">' % _fmt([mx_u, my_u, mz_u]))
    # Torso, shoulders, upper legs, neck, head, hair (visual only; MEBot person/* boxes enforce collision)
    scene.append('      <geom name="human_torso" type="capsule" fromto="-0.11 0 -0.42 -0.09 0 -0.13" size="0.135" rgba="0.22 0.36 0.54 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_shoulders" type="capsule" fromto="-0.10 -0.15 -0.16 -0.10 0.15 -0.16" size="0.068" rgba="0.22 0.36 0.54 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_arm_l" type="capsule" fromto="-0.10 0.17 -0.18 0.04 0.17 -0.38" size="0.044" rgba="0.22 0.36 0.54 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_arm_r" type="capsule" fromto="-0.10 -0.17 -0.18 0.04 -0.17 -0.38" size="0.044" rgba="0.22 0.36 0.54 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_lap_l" type="capsule" fromto="-0.08 0.08 -0.44 0.22 0.08 -0.44" size="0.068" rgba="0.18 0.20 0.26 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_lap_r" type="capsule" fromto="-0.08 -0.08 -0.44 0.22 -0.08 -0.44" size="0.068" rgba="0.18 0.20 0.26 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_neck" type="cylinder" pos="-0.08 0 -0.07" size="0.046 0.05" rgba="0.82 0.67 0.56 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_head" type="ellipsoid" pos="-0.085 0 0.048" size="0.092 0.084 0.112" rgba="0.82 0.67 0.56 1" contype="0" conaffinity="0"/>')
    scene.append('      <geom name="human_hair" type="ellipsoid" pos="-0.10 0 0.082" size="0.095 0.088 0.095" rgba="0.14 0.11 0.09 1" contype="0" conaffinity="0"/>')
    if has_cad and (cad_dir / "human_face_closed.png").exists() and (cad_dir / "human_face_open.png").exists():
        # Textured front face plane facing +X (eyes=89 mm real scale on 0.205 m panel; mouth_uv=(0.50, 0.72) => z_center = +0.045)
        # Slide joint human_mouth_open_jnt: 0.008 -> CLOSED mouth visible, 0.0 -> OPEN mouth slides 4 mm forward!
        scene.append('      <geom name="human_face_closed" type="box" pos="0.000 0 0.045" quat="0.5 0.5 0.5 0.5" size="0.1025 0.1025 0.002" material="mat_face_closed" contype="0" conaffinity="0"/>')
        scene.append('      <body name="human_face_open_body" pos="0.004 0 0.045">')
        scene.append('        <joint name="human_mouth_open_jnt" type="slide" axis="-1 0 0" limited="true" range="0 0.012" damping="20"/>')
        scene.append('        <geom name="human_face_open" type="box" pos="0 0 0" quat="0.5 0.5 0.5 0.5" size="0.1025 0.1025 0.002" material="mat_face_open" contype="0" conaffinity="0" mass="0.001"/>')
        scene.append('      </body>')
    scene.append('    </body>')

    if scenario in ("feeding_bite", "feeding_full", "compare"):
        # Blue bowl + hollow 12-wall clear cup + dynamic food cube(s)
        bx, by = spec.bowl_xy
        tz, bh, r, fl = spec.table_z, spec.bowl_height, spec.bowl_radius, spec.bowl_floor_above_table
        scene.append(
            '    <geom name="blue_bowl_ring" type="cylinder" pos="%s" size="0.075 0.002" rgba="0.15 0.38 0.82 0.85" contype="0" conaffinity="0"/>'
            % _fmt([bx, by, tz + 0.002])
        )
        scene.append(
            '    <geom name="cup_floor" type="cylinder" pos="%s" size="%.5f %.5f" rgba="0.88 0.92 0.96 0.55" friction="0.8 0.01 0.005"/>'
            % (_fmt([bx, by, tz + fl / 2]), r, fl / 2)
        )
        for k in range(12):
            a = 2 * math.pi * k / 12
            R = rpy_matrix(0.0, 0.0, a)
            scene.append(
                '    <geom name="cup_wall_%d" type="box" pos="%s" quat="%s" size="0.003 %.5f %.5f" rgba="0.72 0.88 1.0 0.35"/>'
                % (
                    k,
                    _fmt([bx + r * math.cos(a), by + r * math.sin(a), tz + bh / 2]),
                    _mj_quat_wxyz(R),
                    r * math.tan(math.pi / 12) + 0.002,
                    bh / 2,
                )
            )
        if scenario == "feeding_full":
            # Two realistic 3D textured strawberries inside the cup (multi-bite loop + empty-bowl fork drop-off!)
            has_berry = has_cad and (cad_dir / "strawberry_body.obj").exists()
            food_spots = [
                ("food_cube_1", "food_free_1", "food_geom_1", bx - 0.016, by - 0.013, (28.0, 18.0, 35.0)),
                ("food_cube_2", "food_free_2", "food_geom_2", bx + 0.016, by + 0.013, (-24.0, 32.0, -40.0)),
            ]
            for idx_b, (bnm, jnm, gnm, fx_i, fy_i, rpy_deg) in enumerate(food_spots):
                Rb = rpy_matrix(*np.radians(rpy_deg))
                if has_berry:
                    scene.append(
                        f'    <body name="{bnm}" pos="{_fmt([fx_i, fy_i, tz + fl + 0.0165])}" quat="{_mj_quat_wxyz(Rb)}">'
                        f'\n      <freejoint name="{jnm}"/>'
                        f'\n      <geom name="{gnm}" type="mesh" mesh="cad_strawberry_body" material="mat_strawberry" contype="0" conaffinity="0"/>'
                        f'\n      <geom name="{gnm}_calyx" type="mesh" mesh="cad_strawberry_calyx" rgba="0.16 0.52 0.14 1" contype="0" conaffinity="0"/>'
                        f'\n      <geom name="{gnm}_col" group="3" type="ellipsoid" size="0.0135 0.0135 0.0155" mass="0.016" rgba="0.88 0.14 0.14 0.4" friction="1.1 0.02 0.01"/>'
                        '\n    </body>'
                    )
                else:
                    scene.append(
                        f'    <body name="{bnm}" pos="{_fmt([fx_i, fy_i, tz + fl + spec.food_height_m / 2 + 0.001])}">'
                        f'\n      <freejoint name="{jnm}"/>'
                        f'\n      <geom name="{gnm}" type="box" size="0.011 0.011 0.012" mass="0.012" rgba="0.90 0.24 0.18 1" friction="1.0 0.01 0.005"/>'
                        '\n    </body>'
                    )
        else:
            # Dynamic food cube inside cup
            scene.append(
                f'    <body name="food_cube" pos="{_fmt([bx, by, tz + fl + spec.food_height_m / 2 + 0.001])}">'
                '\n      <freejoint name="food_free"/>'
                '\n      <geom name="food_geom" type="box" size="0.011 0.011 0.012" mass="0.015" rgba="0.88 0.22 0.18 1" friction="1.0 0.01 0.005"/>'
                '\n    </body>'
            )

    extra_eq: list[str] = []
    if scenario in ("fork_pick", "feeding_full", "compare"):
        # Black-box top holder at spec.holder_at + dynamic fork with hollow grooved pocket resting on top!
        hx, hy, hz = spec.holder_at
        ow, ol, od = (0.025 if scenario == "feeding_full" else 0.024), 0.058, 0.0381  # opening: 58 mm long, 38.1 mm deep
        wall = 0.007
        collar_z = hz - od - 0.009 if scenario == "feeding_full" else hz - od - 0.004
        if scenario == "feeding_full":
            # Black-box top holder sitting FLAT ON TOP OF THE TABLE (table_z=0.229 up to rim hz=0.377 -> 148 mm tall,
            # matching real snorlax forward.jpg / look_masks5.jpg): hollow center so the 141.5 mm fork stands vertically
            # completely inside it and lifts STRAIGHT UP out of the box!
            box_h = max(0.04, (collar_z - 0.005) - spec.table_z)
            # Four hollow black-box outer walls resting on table_z up to just below collar_z (zero overlap with fork block!)
            for sy, snm in ((-1, "yn"), (1, "yp")):
                scene.append(
                    '    <geom name="holder_box_%s" type="box" pos="%s" size="0.048 0.008 %.5f" rgba="0.10 0.10 0.12 1" friction="1.1 0.01 0.005"/>'
                    % (snm, _fmt([hx, hy + sy * 0.026, spec.table_z + box_h / 2]), box_h / 2)
                )
            for sx, snm in ((-1, "xn"), (1, "xp")):
                scene.append(
                    '    <geom name="holder_box_%s" type="box" pos="%s" size="0.008 0.034 %.5f" rgba="0.10 0.10 0.12 1" friction="1.1 0.01 0.005"/>'
                    % (snm, _fmt([hx + sx * 0.040, hy, spec.table_z + box_h / 2]), box_h / 2)
                )
            # Base flange sitting flat on the wooden table (like forward.jpg)
            scene.append(
                '    <geom name="holder_base_flange" type="box" pos="%s" size="0.056 0.042 0.006" rgba="0.09 0.09 0.11 1" contype="0" conaffinity="0"/>'
                % _fmt([hx, hy, spec.table_z + 0.006])
            )
            # Inner support ledge at collar_z holding the fork handle block flush at the top of the box
            for sy, snm in ((-1, "yn"), (1, "yp")):
                scene.append(
                    '    <geom name="holder_seat_%s" type="box" pos="%s" size="0.046 0.010 0.005" rgba="0.16 0.16 0.20 1" friction="1.1 0.01 0.005"/>'
                    % (snm, _fmt([hx, hy + sy * 0.022, collar_z]))
                )
            for sx, snm in ((-1, "xn"), (1, "xp")):
                scene.append(
                    '    <geom name="holder_seat_%s" type="box" pos="%s" size="0.010 0.032 0.005" rgba="0.16 0.16 0.20 1" friction="1.1 0.01 0.005"/>'
                    % (snm, _fmt([hx + sx * 0.036, hy, collar_z]))
                )
        else:
            # Pedestal stand from table up to holder bottom
            ped_h = max(0.02, (hz - od - 0.008) - spec.table_z)
            scene.append(
                '    <geom name="holder_pedestal" type="box" pos="%s" size="0.042 0.030 %.5f" rgba="0.10 0.10 0.12 1" friction="0.9 0.01 0.005"/>'
                % (_fmt([hx, hy, spec.table_z + ped_h / 2]), ped_h / 2)
            )
            # Outer guide lip of black box (low collar around the fork block so fork lifts straight up cleanly)
            scene.append(
                '    <geom name="holder_seat" type="box" pos="%s" size="0.042 0.030 0.004" rgba="0.18 0.18 0.22 1" friction="0.9 0.01 0.005"/>'
                % _fmt([hx, hy, collar_z])
            )
        if scenario in ("fork_pick", "feeding_full"):
            # Dynamic hollow rectangular fork handle block (opening 58 mm along X so fingers open along X into walls!)
            # Resting on holder_seat at collar_z + 0.005 -> block top rim is at hz!
            Rh = rpy_matrix(0.0, 0.0, math.radians(spec.holder_yaw_deg))
            col_grp = ""  # render actual hollow grey-slate top handle walls + jet-black rectangular opening (matches real snorlax look_masks5.jpg!)
            scene.append(f'    <body name="dynamic_fork" pos="{_fmt([hx, hy, hz])}" quat="{_mj_quat_wxyz(Rh)}">')
            scene.append('      <freejoint name="fork_free"/>')
            scene.append('      <site name="dyn_fork_origin" pos="0 0 0" size="0.006" rgba="0.2 0.8 1 1"/>')
            # Jet-black interior floor of the 24 x 58 mm rectangular opening (gives crisp SAM3 contrast like look_masks5.jpg!)
            scene.append(
                '      <geom name="fork_block_floor" type="box" pos="0 0 %.5f" size="%.5f %.5f 0.003" mass="0.020" rgba="0.02 0.02 0.03 1" friction="1.4 0.01 0.005"/>'
                % (-od - 0.001, ol / 2 + wall, ow / 2 + wall)
            )
            # Two end walls (at ±ol/2 = ±29 mm along X) — grey-slate outer top rim like real snorlax look_masks5.jpg!
            for sgn, nm in ((-1, "xn"), (1, "xp")):
                scene.append(
                    '      <geom name="fork_block_wall_%s" type="box" pos="%.5f 0 %.5f" size="%.5f %.5f %.5f" mass="0.015" rgba="0.42 0.48 0.54 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
                    % (nm, sgn * (ol / 2 + wall / 2), -od / 2, wall / 2, ow / 2 + wall, od / 2)
                )
                # Upper + lower groove lips framing Solid_Gripper_Tip's outer bump (50.8 mm clear entry > 38.2 mm closed span;
                # locks bumps cleanly at z=-5.5..-25.5 mm with generous release clearance and full up/down form-closure!)
                scene.append(
                    '      <geom name="fork_groove_lip_%s" group="3" type="box" pos="%.5f 0 -0.0020" size="0.0018 %.5f 0.0020" mass="0.002" rgba="0.03 0.03 0.04 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
                    % (nm, sgn * (ol / 2 - 0.0018), ow / 2)
                )
                scene.append(
                    '      <geom name="fork_groove_bot_%s" group="3" type="box" pos="%.5f 0 -0.0310" size="0.0018 %.5f 0.0020" mass="0.002" rgba="0.03 0.03 0.04 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
                    % (nm, sgn * (ol / 2 - 0.0018), ow / 2)
                )
            # Two side walls (at ±ow/2 = ±12.5 mm along Y) — grey-slate outer top rim
            for sgn, nm in ((-1, "yn"), (1, "yp")):
                scene.append(
                    '      <geom name="fork_block_wall_%s" type="box" pos="0 %.5f %.5f" size="%.5f %.5f %.5f" mass="0.015" rgba="0.42 0.48 0.54 1" friction="2.0 0.03 0.01"/>'
                    % (nm, sgn * (ow / 2 + wall / 2), -od / 2, ol / 2, wall / 2, od / 2)
                )
            # Dark matte interior lining along inside walls so the hollow opening reads crisp jet-black to SAM3
            scene.append(
                '      <geom name="fork_opening_dark_vis" type="box" pos="0 0 -0.035" size="%.5f %.5f 0.002" rgba="0.01 0.01 0.01 1" contype="0" conaffinity="0"/>'
                % (ol / 2 - 0.001, ow / 2 - 0.001)
            )
            if has_cad and scenario != "feeding_full":
                scene.append(
                    '      <geom name="fork_cad_vis" type="mesh" mesh="cad_fork_top" pos="0 0 -0.036" quat="0 1 0 0" rgba="0.13 0.14 0.17 1" contype="0" conaffinity="0"/>'
                )
            if scenario == "feeding_full":
                # 28.5 cm camera-to-tip fork geometry matching SiteSpec(glass_to_tip_m=0.285):
                # tip_in_tool_z = 0.1781 m, rim_in_tool_z = 0.0366 m -> fork extends 141.5 mm below block rim
                # (fits completely inside the 148 mm black box sitting flat on table_z = 0.229 m!).
                fork_tip_z = -(float(spec.tip_in_tool[2]) - 0.0366)
                scene.append(f'      <site name="fork_tip" pos="0 0 {fork_tip_z:.4f}" size="0.007" rgba="0.98 0.82 0.15 1"/>')
                scene.append(
                    f'      <geom name="fork_shaft" type="capsule" fromto="0 0 -0.036 0 0 {fork_tip_z + 0.026:.4f}" size="0.0036" mass="0.012" rgba="0.82 0.85 0.90 1" contype="0" conaffinity="0"/>'
                )
                for dx in (-0.0075, 0.0, 0.0075):
                    scene.append(
                        f'      <geom name="fork_tine_{int(round(dx * 1000))}" type="capsule" fromto="{dx:.4f} 0 {fork_tip_z + 0.026:.4f} {dx:.4f} 0 {fork_tip_z:.4f}" size="0.0016" mass="0.002" rgba="0.92 0.94 0.96 1" contype="0" conaffinity="0"/>'
                    )
                # Dynamic weld constraints (inactive initially) toggled when tines pierce food_cube_1 / food_cube_2!
                extra_eq.append(
                    '    <weld name="weld_food_1" body1="dynamic_fork" body2="food_cube_1" active="false" solref="0.015 1" solimp="0.9 0.95 0.002"/>'
                )
                extra_eq.append(
                    '    <weld name="weld_food_2" body1="dynamic_fork" body2="food_cube_2" active="false" solref="0.015 1" solimp="0.9 0.95 0.002"/>'
                )
            else:
                scene.append(
                    '      <geom name="fork_block_tines_vis" type="capsule" fromto="0.044 0 -0.02 0.044 0 -0.14" size="0.003" mass="0.01" rgba="0.85 0.88 0.92 1" contype="0" conaffinity="0"/>'
                )
            scene.append("    </body>")

    if scenario == "drinking":
        # Real black Cup Assembly CAD (Cup_Assembly_(1).stp):
        #   - tumbler radius 44.45 mm, rim height 225.6 mm, straw tip (0, -126.9, 259.3) mm opposite handle
        #   - Universal Cup Holder v3 handle window: along +Y (58.4..112.2 mm from cup axis, 53.8 mm wide), Z = 95..205 mm
        #   - Upper grooved locking pocket at Z = 175..205 mm (fingertips slide through along +X, open horizontally along +-Y).
        # Collision proxies sit 1:1 on the real CAD geometry (group="3" so only the real black CAD renders visually).
        # Placed with yaw = -20 deg (cup_yaw_deg) so handle hole faces radially toward flatbot's base (-X) and straw points -Y
        # at pickup -> smooth -90 deg carry turn aims straw straight along -X into user's mouth (mirror of isaac_demo.mp4).
        mx, my = mug_pos
        tz = spec.table_z
        mh = 0.225
        mr = 0.0445
        cup_yaw_rad = math.radians(-20.0)
        cq = f"{math.cos(cup_yaw_rad / 2):.6f} 0 0 {math.sin(cup_yaw_rad / 2):.6f}"
        col_grp = ' group="3"' if has_cad else ""
        scene.append(f'    <body name="dynamic_mug" pos="{_fmt([mx, my, tz + 0.001])}" quat="{cq}">')
        scene.append('      <freejoint name="mug_free"/>')
        scene.append('      <site name="mug_origin" pos="0 0 0.11" size="0.008" rgba="0.9 0.5 0.1 1"/>')
        # Straw & cup lid rotated +90 deg about Z inside the holder so straw points along +X_cup == +z_tool
        # (parallel to the OAK-D Pro wrist camera optical axis, replicating feeding's face-on delivery orientation!)
        scene.append('      <site name="straw_tip" pos="0.1269 0 0.2593" size="0.010" rgba="0.2 0.95 0.4 1"/>')
        if has_cad:
            scene.append(
                '      <geom name="cad_cup_body_vis" type="mesh" mesh="cad_cup_body" pos="0 0 0" quat="0.707107 0 0 0.707107" rgba="0.10 0.11 0.13 1" contype="0" conaffinity="0"/>'
            )
            scene.append(
                '      <geom name="cad_cup_holder_vis" type="mesh" mesh="cad_cup_holder" pos="0 0 0" rgba="0.16 0.17 0.20 1" contype="0" conaffinity="0"/>'
            )
            scene.append(
                '      <geom name="cad_cup_bracket_vis" type="mesh" mesh="cad_cup_bracket" pos="0 0 0" quat="0.707107 0 0 0.707107" rgba="0.28 0.30 0.34 1" contype="0" conaffinity="0"/>'
            )
        # 1:1 collision proxy for tumbler body + Universal Cup Holder v3 window (Y in [0.0584, 0.1122], Z in [0.095, 0.205])
        scene.append(
            f'      <geom name="mug_body"{col_grp} type="cylinder" pos="0 0 {mh / 2:.4f}" size="{mr:.4f} {mh / 2:.4f}" mass="0.18" rgba="0.12 0.13 0.15 1" friction="1.6 0.02 0.01"/>'
        )
        scene.append(
            f'      <geom name="mug_handle_top"{col_grp} type="box" pos="0 0.0853 0.211" size="0.014 0.038 0.006" mass="0.01" rgba="0.16 0.18 0.20 1" friction="2.2 0.03 0.01"/>'
        )
        scene.append(
            f'      <geom name="mug_handle_bot"{col_grp} type="box" pos="0 0.0853 0.089" size="0.014 0.038 0.006" mass="0.01" rgba="0.16 0.18 0.20 1" friction="2.2 0.03 0.01"/>'
        )
        # Exact CAD walls from cup_holder_upright.stl:
        #   - Lower/mid window (Z=95..176 mm): inner=53.5 mm, outer=116.1 mm (62.6 mm wide open)
        #   - Upper trapezoidal groove pocket (Z=178..205 mm): inner=57.2 mm, outer=113.4 mm (56.2 mm locking width)
        # Fingers open ALL THE WAY (ctrl=0.0) until the outer bumps of Solid_Gripper_Tip_(2).stp seat flush in the grooves!
        scene.append(
            f'      <geom name="mug_handle_inner"{col_grp} type="box" pos="0 0.0470 0.150" size="0.015 0.0070 0.056" mass="0.01" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
        )
        scene.append(
            f'      <geom name="mug_handle_bar"{col_grp} type="box" pos="0 0.1231 0.150" size="0.015 0.0070 0.056" mass="0.01" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
        )
        # Upper pocket groove walls (inner face y=57.2 mm, outer face y=113.4 mm) + front/back trapezoidal form-closure lips
        scene.append(
            f'      <geom name="mug_groove_wall_in"{col_grp} type="box" pos="0 0.0542 0.192" size="0.015 0.0030 0.014" mass="0.003" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
        )
        scene.append(
            f'      <geom name="mug_groove_wall_out"{col_grp} type="box" pos="0 0.1164 0.192" size="0.015 0.0030 0.014" mass="0.003" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
        )
        for sx, sname in ((-0.0170, "front"), (0.0170, "back")):
            scene.append(
                f'      <geom name="mug_lip_{sname}_in"{col_grp} type="box" pos="{sx:.4f} 0.0585 0.192" size="0.0030 0.0025 0.014" mass="0.001" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
            )
            scene.append(
                f'      <geom name="mug_lip_{sname}_out"{col_grp} type="box" pos="{sx:.4f} 0.1121 0.192" size="0.0030 0.0025 0.014" mass="0.001" rgba="0.16 0.18 0.20 1" friction="2.5 0.05 0.02" solimp="0.98 0.995 0.001" solref="0.004 1"/>'
            )
        scene.append("    </body>")

    # Studio cameras for crisp multi-view HUD rendering
    cams = [
        '    <camera name="overview" pos="1.15 -1.35 1.15" xyaxes="0.72 0.69 0.0 -0.26 0.27 0.93" fovy="46"/>',
        '    <camera name="side_view" pos="0.20 -1.55 0.65" xyaxes="1.0 0.0 0.0 0.0 0.15 0.99" fovy="45"/>',
        '    <camera name="closeup" pos="1.05 -0.68 0.68" xyaxes="0.58 0.81 0.0 -0.35 0.25 0.90" fovy="38"/>',
    ]

    xml_lines = [
        f'<mujoco model="flatbot_{scenario}">',
        '  <compiler angle="radian"/>',
        '  <option timestep="0.002" impratio="15" integrator="implicitfast" cone="elliptic" iterations="80"/>',
        '  <visual><global offwidth="1280" offheight="720"/><headlight diffuse="0.50 0.50 0.50" ambient="0.28 0.28 0.28"/></visual>',
        "  <default>",
        *block("default"),
        "  </default>",
        "  <asset>",
        *block("asset"),
        *extra_assets,
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0.6 -0.3 2.0" dir="0 0 -1" diffuse="0.80 0.80 0.80"/>',
        '    <light pos="0.5 -0.28 0.95" dir="-1 0 -0.25" diffuse="0.35 0.35 0.35"/>',
        '    <light pos="-0.5 -1.0 1.4" dir="0.5 0.7 -0.6" diffuse="0.45 0.45 0.45"/>',
        *cams,
        "    " + ET.tostring(base, encoding="unicode").strip(),
        *mebot,
        *scene,
        "  </worldbody>",
        "  <contact>",
        *block("contact"),
        "  </contact>",
        "  <equality>",
        *block("equality"),
        *extra_eq,
        "  </equality>",
        "  <tendon>",
        *block("tendon"),
        "  </tendon>",
        "  <actuator>",
        *block("actuator"),
        "  </actuator>",
        "</mujoco>",
    ]
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text("\n".join(xml_lines) + "\n")
    return out_xml


# ------------------------------------------------------------------ closed-loop simulator & HUD renderer
def _best_ik(kin: Chain, p: np.ndarray, R: np.ndarray, seeds: list[np.ndarray]) -> np.ndarray | None:
    """Solve IK from multiple seeds and pick the solution with the largest joint-limit margin."""
    best_q, best_m = None, -1e9
    for s in seeds:
        q = kin.ik(p, R, s)
        if q is not None:
            m = margin_deg(kin, q)
            if m > best_m:
                best_q, best_m = np.asarray(q, float), m
    return best_q


def _line_ik(kin: Chain, q0: np.ndarray, p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, R1: np.ndarray, steps: int = 25) -> np.ndarray:
    """Continuous straight-line Cartesian IK homotopy with SLERP-like rotation interpolation."""
    from scipy.spatial.transform import Rotation, Slerp
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([R0, R1]))
    path = [np.asarray(q0, float)]
    q_cur = np.asarray(q0, float)
    for k in range(1, steps + 1):
        s = k / steps
        p_s = (1.0 - s) * p0 + s * p1
        R_s = slerp(s).as_matrix()
        q_next = kin.ik(p_s, R_s, steered(kin, q_cur))
        if q_next is None:
            raise RuntimeError(f"Cartesian IK failed at step {k}/{steps} p={np.round(p_s, 3).tolist()}")
        q_cur = np.asarray(q_next, float)
        path.append(q_cur)
    return np.array(path)


def _interp_joints(q0_deg: np.ndarray, q1_deg: np.ndarray, steps: int) -> np.ndarray:
    """Shortest-path joint interpolation respecting Kinova continuous (1,3,5,7) vs bounded (2,4,6) joints."""
    q0 = np.asarray(q0_deg, float)
    q1 = np.asarray(q1_deg, float).copy()
    for i in (0, 2, 4, 6):
        d = (q1[i] - q0[i] + 180.0) % 360.0 - 180.0
        q1[i] = q0[i] + d
    s = np.linspace(0.0, 1.0, max(2, steps))
    # Smooth minimum-jerk time scaling 10s^3 - 15s^4 + 6s^5
    u = 10 * s**3 - 15 * s**4 + 6 * s**5
    return q0[None, :] + u[:, None] * (q1 - q0)[None, :]


def _unwrap_to_rad(q_deg: np.ndarray, prev_rad: np.ndarray) -> np.ndarray:
    """Map degrees to continuous radians nearest prev_rad for unbounded joints so PD actuator never wraps 360 deg."""
    out = np.radians(q_deg)
    for i in (0, 2, 4, 6):
        d = (out[i] - prev_rad[i] + math.pi) % (2 * math.pi) - math.pi
        out[i] = prev_rad[i] + d
    return out


class HudVideo:
    def __init__(self, path: Path, fps: int = 30, w: int = 1280, h: int = 720):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h, self.fps = w, h, fps
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
        )
        self.f_big = _font(18)
        self.f_sm = _font(14)

    def write(self, ov: np.ndarray, cl: np.ndarray, wr: np.ndarray, title: str, lines: list[str], ok: bool) -> Image.Image:
        canvas = Image.new("RGB", (self.w, self.h), (16, 18, 24))
        # Left: overview (760x580), Top-right: closeup (500x320), Bottom-right: wrist camera (500x260)
        canvas.paste(Image.fromarray(ov).resize((760, 580)), (10, 50))
        canvas.paste(Image.fromarray(cl).resize((490, 310)), (780, 50))
        canvas.paste(Image.fromarray(wr).resize((490, 260)), (780, 370))
        draw = ImageDraw.Draw(canvas)
        badge = (40, 190, 100) if ok else (225, 65, 65)
        draw.rectangle([0, 0, self.w, 42], fill=(24, 28, 38))
        draw.rectangle([10, 8, 22, 34], fill=badge)
        draw.text((32, 11), title, fill=(240, 244, 250), font=self.f_big)
        draw.text((20, 56), "OVERVIEW", fill=(255, 255, 255), font=self.f_sm)
        draw.text((790, 56), "CLOSE-UP", fill=(255, 255, 255), font=self.f_sm)
        draw.text((790, 376), "WRIST CAMERA (OAK-D PRO)", fill=(255, 255, 255), font=self.f_sm)
        # Telemetry footer
        draw.rectangle([0, 640, self.w, self.h], fill=(22, 25, 34))
        for idx, line in enumerate(lines[:3]):
            draw.text((16, 648 + idx * 22), line, fill=(210, 220, 232), font=self.f_sm)
        assert self.proc.stdin is not None
        self.proc.stdin.write(canvas.tobytes())
        return canvas

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()


def _detect_unexpected_contacts(m: mujoco.MjModel, d: mujoco.MjData, allowed_pairs: set[tuple[str, str]]) -> list[tuple[str, str, float]]:
    hits = []
    for k in range(d.ncon):
        c = d.contact[k]
        if c.dist > -0.002:  # ignore touching/grazing < 2 mm
            continue
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or str(c.geom1)
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or str(c.geom2)
        if g1.startswith("base_link") or g2.startswith("base_link"):
            continue
        # Ignore internal arm/gripper self-contacts
        if (g1.startswith("2f85_") and g2.startswith("2f85_")):
            continue
        ok = False
        for p1, p2 in allowed_pairs:
            if (g1.startswith(p1) and g2.startswith(p2)) or (g2.startswith(p1) and g1.startswith(p2)):
                ok = True
                break
        if not ok:
            hits.append((g1, g2, round(1000.0 * c.dist, 1)))
    return hits


def run_segments(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    kin: Chain,
    segments: list[tuple[str, np.ndarray, float, float]],  # (phase, q_deg_traj (N,7), grip_ctrl, duration_s)
    video_path: Path,
    keyframe_dir: Path,
    allowed_contacts: set[tuple[str, str]],
    scenario_title: str,
    save_phases: set[str],
    extra_probe=None,
) -> dict:
    """Execute closed-loop PD trajectory in MuJoCo, record metrics + GPU EGL video."""
    arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]
    r_drv_adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "2f85_right_driver_joint")]
    tool_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_frame")
    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fork_tip")

    # Initialize arm cleanly at first waypoint
    q0_rad = np.radians(segments[0][1][0])
    mujoco.mj_resetData(m, d)
    for idx, adr in enumerate(arm_qadr):
        d.qpos[adr] = q0_rad[idx]
    d.ctrl[:7] = q0_rad
    d.ctrl[7] = segments[0][2]
    for _ in range(150):
        mujoco.mj_step(m, d)

    r_ov = mujoco.Renderer(m, 580, 760)
    r_cl = mujoco.Renderer(m, 310, 490)
    r_wr = mujoco.Renderer(m, 260, 490)
    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0  # hide OAK-D collision proxy spheres from the wrist camera's own lens!
    vid = HudVideo(video_path, fps=30)
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    dt = m.opt.timestep
    render_every = max(1, int(round(1.0 / (30.0 * dt))))
    step_count = 0
    prev_cmd_rad = q0_rad.copy()

    worst_margin = 999.0
    max_torque = 0.0
    max_track_err_deg = 0.0
    unexpected_log: dict[str, list] = {}
    phase_metrics: dict[str, dict] = {}
    saved_kf: set[str] = set()

    for phase, traj_deg, grip_ctrl, dur_s in segments:
        n_sim = max(20, int(round(dur_s / dt)))
        phase_hits = 0
        for s in range(n_sim):
            u = s / max(1, n_sim - 1)
            fidx = u * (len(traj_deg) - 1)
            i0 = int(fidx)
            i1 = min(len(traj_deg) - 1, i0 + 1)
            q_des_deg = (1 - (fidx - i0)) * traj_deg[i0] + (fidx - i0) * traj_deg[i1]
            cmd_rad = _unwrap_to_rad(q_des_deg, prev_cmd_rad)
            prev_cmd_rad = cmd_rad
            d.ctrl[:7] = cmd_rad
            d.ctrl[7] = grip_ctrl
            mujoco.mj_step(m, d)
            step_count += 1

            q_now_rad = np.array([d.qpos[a] for a in arm_qadr])
            q_now_deg = np.degrees(q_now_rad)
            err_deg = float(np.max(np.abs(np.degrees(q_now_rad - cmd_rad))))
            max_track_err_deg = max(max_track_err_deg, err_deg)
            marg = margin_deg(kin, q_now_deg)
            worst_margin = min(worst_margin, marg)
            trq = float(np.max(np.abs(d.actuator_force[:7])))
            max_torque = max(max_torque, trq)

            hits = _detect_unexpected_contacts(m, d, allowed_contacts)
            if hits:
                phase_hits += 1
                if phase not in unexpected_log:
                    unexpected_log[phase] = hits[:4]

            if step_count % render_every == 0 or s == n_sim - 1:
                r_ov.update_scene(d, camera="overview")
                r_cl.update_scene(d, camera="closeup")
                r_wr.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
                p_tool = d.site_xpos[tool_sid]
                p_tip = d.site_xpos[tip_sid] if tip_sid >= 0 else p_tool
                grip_frac = float(d.qpos[r_drv_adr]) / 0.8
                extra_txt = extra_probe(m, d, phase) if extra_probe else ""
                lines = [
                    f"Phase: {phase:22s} | t={step_count*dt:5.2f}s | grip={grip_frac:.2f} (ctrl={grip_ctrl:3.0f}) | j_margin={marg:5.1f} deg | max_trq={trq:5.1f} Nm",
                    f"Tool: ({p_tool[0]:+.3f}, {p_tool[1]:+.3f}, {p_tool[2]:+.3f}) | Tip: ({p_tip[0]:+.3f}, {p_tip[1]:+.3f}, {p_tip[2]:+.3f}) | track_err={err_deg:.2f} deg",
                    f"Unexpected contacts: {len(hits)} {hits[:2] if hits else 'NONE'}  {extra_txt}",
                ]
                img = vid.write(
                    r_ov.render(), r_cl.render(), r_wr.render(),
                    f"{scenario_title}  [{phase}]", lines, ok=(len(hits) == 0),
                )
                if phase in save_phases and s >= n_sim - render_every and phase not in saved_kf:
                    img.save(keyframe_dir / f"{phase}.png")
                    saved_kf.add(phase)

        # Record end-of-phase snapshot
        grip_frac = float(d.qpos[r_drv_adr]) / 0.8
        pm = dict(
            grip_closed_frac=round(grip_frac, 3),
            unexpected_steps=phase_hits,
            end_tool_xyz=[round(float(v), 4) for v in d.site_xpos[tool_sid]],
        )
        if extra_probe:
            pm["probe"] = extra_probe(m, d, phase)
        phase_metrics[phase] = pm

    vid.close()
    r_ov.close()
    r_cl.close()
    r_wr.close()
    return dict(
        ok=(len(unexpected_log) == 0),
        worst_margin_deg=round(worst_margin, 2),
        max_torque_nm=round(max_torque, 2),
        max_track_err_deg=round(max_track_err_deg, 2),
        unexpected_contacts=unexpected_log,
        phases=phase_metrics,
        video=str(video_path),
    )


# ------------------------------------------------------------------ Scenario A: Fork Pick & Put-Back
def run_fork_pick(kin: Chain, ramms_sim: Path, curobo_dir: Path, poses_dir: Path, out_dir: Path) -> dict:
    spec = SiteSpec()
    hx, hy, hz = spec.holder_at
    # Align the MuJoCo dynamic pocket rim to where the 2F-85 silicone pads (center z~0.036 m when half-open at 0.57)
    # sit when the arm runs flatbot's exact 0.7.1 joint trajectory (which targets spec.fingertips_in_tool[2] = 0.0216 m)
    tip_delta = 0.036 - float(spec.fingertips_in_tool[2])
    mj_spec = SiteSpec(holder_at=(hx, hy, hz - tip_delta))
    xml = build_dynamic_mjcf("fork_pick", out_dir / "flatbot_fork_pick.xml", ramms_sim, curobo_dir, mj_spec)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    q_look = np.array(json.loads((poses_dir / "fork_look.json").read_text())["joints_deg"], float)
    ft = spec.fingertips_in_tool
    # Try both 0 deg and 180 deg yaw (fingers open along ±x_tool = 58 mm pocket axis), picking roomiest IK
    best = None
    for yaw in (0.0, 180.0):
        R_down = _down_R(yaw, 0.0)
        p_hover = np.array([hx, hy, hz + spec.holder_above_m]) - R_down @ ft
        p_in = np.array([hx, hy, hz - spec.holder_insert_m]) - R_down @ ft
        p_lift = np.array([hx, hy, hz - spec.holder_insert_m + spec.holder_lift_m]) - R_down @ ft
        qh = _best_ik(kin, p_hover, R_down, [q_look, q_look + np.array([0, 0, 0, 0, 0, 0, 90]), q_look - np.array([0, 0, 0, 0, 0, 0, 90])])
        if qh is None:
            continue
        try:
            ti = _line_ik(kin, qh, p_hover, R_down, p_in, R_down, steps=25)
            tl = _line_ik(kin, ti[-1], p_in, R_down, p_lift, R_down, steps=30)
        except RuntimeError:
            continue
        worst_m = min(margin_deg(kin, q) for q in np.vstack([ti, tl]))
        if best is None or worst_m > best[0]:
            best = (worst_m, qh, ti, tl)
    assert best is not None, "fork pick chain IK failed"
    _, q_hover, tr_in, tr_lift = best
    q_in = tr_in[-1]
    q_lift = tr_lift[-1]

    # Put-back: exact reverse of lift (seat back on pedestal) -> close fingers -> up to hover -> look
    tr_lower = tr_lift[::-1]
    tr_up = tr_in[::-1]

    segments = [
        ("1_fork_look", np.tile(q_look, (5, 1)), 255.0, 0.4),
        ("2_hover", _interp_joints(q_look, q_hover, 30), 255.0, 1.0),
        ("3_insert", tr_in, 255.0, 1.2),
        ("4_hold_open", np.tile(q_in, (10, 1)), 0.0, 0.9),          # open fingers inside 58 mm pocket!
        ("5_lift_70mm", tr_lift, 0.0, 1.4),                          # lift fork straight up 70 mm!
        ("6_hold_lifted", np.tile(q_lift, (10, 1)), 0.0, 0.6),       # hold aloft to prove gravity stability!
        ("7_lower_seat", tr_lower, 0.0, 1.4),                        # put back straight down onto seat
        ("8_release_close", np.tile(q_in, (10, 1)), 255.0, 0.9),     # close fingers to release
        ("9_retract_up", tr_up, 255.0, 1.0),                         # rise out of pocket
        ("10_back_look", _interp_joints(q_hover, q_look, 30), 255.0, 1.0),
    ]

    fork_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "dyn_fork_origin")
    z0 = hz - tip_delta

    def probe(_m, _d, _phase):
        fz = float(_d.site_xpos[fork_sid][2])
        fxy = float(np.linalg.norm(_d.site_xpos[fork_sid][:2] - np.array([hx, hy])))
        return f"fork_dz={(fz - z0)*1000:+.1f}mm xy_err={fxy*1000:.1f}mm"

    allowed = {
        ("2f85_", "fork_block_"),
        ("fork_block_", "holder_"),
        ("holder_", "table"),
        ("mebot_", "mebot_"),
        ("mebot_", "table"),
    }
    res = run_segments(
        m, d, kin, segments,
        out_dir / "pick_put_fork.mp4",
        out_dir / "keyframes_fork",
        allowed,
        "FLATBOT 0.7.1 — FORK PICK & PUT-BACK (BLACK BOX TOP HOLDER)",
        {"2_hover", "3_insert", "4_hold_open", "6_hold_lifted", "8_release_close"},
        extra_probe=probe,
    )
    lift_probe = res["phases"]["6_hold_lifted"]["probe"]
    end_probe = res["phases"]["10_back_look"]["probe"]
    grip_held = res["phases"]["4_hold_open"]["grip_closed_frac"]
    grip_rel = res["phases"]["8_release_close"]["grip_closed_frac"]
    res["summary"] = dict(
        grip_at_hold=grip_held,
        grip_at_release=grip_rel,
        lifted_state=lift_probe,
        reseated_state=end_probe,
        mj_pad_vs_ruler_offset_mm=round(tip_delta * 1000, 1),
    )
    return res


# ------------------------------------------------------------------ Scenario B: Full Feeding Bite
def run_feeding_bite(kin: Chain, ramms_sim: Path, curobo_dir: Path, poses_dir: Path, out_dir: Path) -> dict:
    spec = SiteSpec(bowl_xy=(0.50, -0.10))
    xml = build_dynamic_mjcf("feeding_bite", out_dir / "flatbot_feeding_bite.xml", ramms_sim, curobo_dir, spec)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    q_home = np.array(json.loads((poses_dir / "home.json").read_text())["joints_deg"], float)
    q_over = np.array(json.loads((poses_dir / "overlook.json").read_text())["joints_deg"], float)
    q_del = np.array(json.loads((poses_dir / "deliver.json").read_text())["joints_deg"], float)

    # Build exact 0.7.1 acquisition chain from overlook (22 deg tilt)
    p_ov, R_ov = kin.fk(q_over)
    tip_tool = spec.tip_in_tool
    bx, by = spec.bowl_xy
    rim_z = spec.table_z + spec.bowl_height
    plunge_z = spec.table_z + spec.bowl_floor_above_table + spec.punch_floor_margin_m

    p_over_tool = np.array([bx, by, rim_z + 0.030]) - R_ov @ tip_tool
    p_plunge_tool = np.array([bx, by, plunge_z]) - R_ov @ tip_tool

    tr_to_over = _line_ik(kin, q_over, p_ov, R_ov, p_over_tool, R_ov, steps=20)
    tr_plunge = _line_ik(kin, tr_to_over[-1], p_over_tool, R_ov, p_plunge_tool, R_ov, steps=20)
    # Late-turn scoop curve matching acquire.py (rot_exp = 3.0, turn_deg = -90 about base +x)
    tr_scoop_list = [tr_plunge[-1]]
    q_cur = tr_plunge[-1]
    for s in np.linspace(0.0, 1.0, 30)[1:]:
        ang_deg = float(spec.scoop_turn_deg) * (s ** spec.scoop_rot_exp)
        R_s = rot("x", ang_deg) @ R_ov
        tip_s = np.array([bx, by, plunge_z + s * (rim_z + spec.scoop_lift_m - plunge_z)])
        p_s = tip_s - R_s @ tip_tool
        q_next = kin.ik(p_s, R_s, steered(kin, q_cur))
        assert q_next is not None, f"scoop IK failed at s={s:.2f}"
        tr_scoop_list.append(np.asarray(q_next, float))
        q_cur = np.asarray(q_next, float)
    tr_scoop = np.array(tr_scoop_list)

    # Delivery straight approach to mouth (-0.18, -0.28, 0.58)
    p_del, R_del = kin.fk(q_del)
    mouth = np.array(spec.mouth)
    dv = mouth - (p_del + R_del @ tip_tool)
    app_dir = dv / max(1e-9, float(np.linalg.norm(dv)))
    p_present = (mouth - app_dir * spec.delivery_stop_m) - R_del @ tip_tool
    tr_approach = _line_ik(kin, q_del, p_del, R_del, p_present, R_del, steps=25)

    segments = [
        ("1_home", np.tile(q_home, (5, 1)), 255.0, 0.4),
        ("2_to_overlook", _interp_joints(q_home, q_over, 45), 255.0, 1.8),
        ("3_over_cup", tr_to_over, 255.0, 0.8),
        ("4_plunge", tr_plunge, 255.0, 1.0),
        ("5_scoop_turn", tr_scoop, 255.0, 1.8),
        ("6_swing_deliver", _interp_joints(tr_scoop[-1], q_del, 55), 255.0, 2.2),
        ("7_approach_mouth", tr_approach, 255.0, 1.4),
        ("8_bite_wait", np.tile(tr_approach[-1], (10, 1)), 255.0, 0.6),
        ("9_retract", tr_approach[::-1], 255.0, 1.2),
        ("10_return_home", _interp_joints(q_del, q_home, 50), 255.0, 1.8),
    ]

    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fork_tip")
    food_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "food_geom")

    def probe(_m, _d, phase):
        tip = _d.site_xpos[tip_sid]
        food = _d.geom_xpos[food_gid]
        dm = float(np.linalg.norm(tip - mouth)) * 1000
        df = float(np.linalg.norm(tip - food)) * 1000
        return f"tip_to_food={df:.1f}mm tip_to_mouth={dm:.1f}mm"

    allowed = {
        ("fork_tine_", "food_geom"),
        ("fork_shaft", "food_geom"),
        ("food_geom", "cup_"),
        ("cup_", "table"),
        ("mebot_", "mebot_"),
        ("mebot_", "table"),
    }
    return run_segments(
        m, d, kin, segments,
        out_dir / "feeding_bite.mp4",
        out_dir / "keyframes_feeding",
        allowed,
        "FLATBOT 0.7.1 — FULL FEEDING BITE (29.5in TABLE, 14.5in FORK)",
        {"2_to_overlook", "4_plunge", "5_scoop_turn", "7_approach_mouth"},
        extra_probe=probe,
    )


# ------------------------------------------------------------------ Scenario C: Full Drinking Cycle
def run_drinking_cycle(kin: Chain, ramms_sim: Path, curobo_dir: Path, drink_poses_dir: Path, out_dir: Path) -> dict:
    # Import exact certified DrinkSpec from sibling rammp-drinking repo
    drink_root = Path(drink_poses_dir).resolve().parent.parent
    if str(drink_root) not in sys.path:
        sys.path.insert(0, str(drink_root))
    from rammp_drinking.certify import DrinkSpec

    dspec = DrinkSpec()
    P = dspec.grasp_poses()
    # Align MuJoCo mug C-handle hole center (mx - 0.067, my) with 2F-85 half-open pad center at inside_top!
    p_it, R_grasp = P["inside_top"]
    pad_mid_at_inside = p_it + R_grasp @ np.array([0.0, 0.0, 0.036])
    mx = float(pad_mid_at_inside[0] + 0.067)
    my = float(pad_mid_at_inside[1])
    tz = dspec.table_z
    spec = SiteSpec(table_z=tz)
    xml = build_dynamic_mjcf("drinking", out_dir / "flatbot_drinking.xml", ramms_sim, curobo_dir, spec, mug_pos=(mx, my))
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    q_gaze = np.array(json.loads((drink_poses_dir / "drink_gaze.json").read_text())["joints_deg"], float)
    q_hold = np.array(json.loads((drink_poses_dir / "drink_hold.json").read_text())["joints_deg"], float)
    q_del = np.array(json.loads((drink_poses_dir / "drink_deliver.json").read_text())["joints_deg"], float)

    from rammp_feeding.certify import _seed_bank
    seeds = [q_gaze, q_hold, *[np.asarray(s, float) for s in _seed_bank("-y")]]
    q_above = _best_ik(kin, P["above_pre"][0], R_grasp, seeds)
    assert q_above is not None, "drinking above_pre IK failed"
    tr_down = _line_ik(kin, q_above, P["above_pre"][0], R_grasp, P["pre"][0], R_grasp, steps=20)
    tr_in = _line_ik(kin, tr_down[-1], P["pre"][0], R_grasp, P["inside_bottom"][0], R_grasp, steps=20)
    tr_up_in = _line_ik(kin, tr_in[-1], P["inside_bottom"][0], R_grasp, P["inside_top"][0], R_grasp, steps=10)
    tr_lift = _line_ik(kin, tr_up_in[-1], P["inside_top"][0], R_grasp, P["lifted"][0], R_grasp, steps=25)

    p_hold, R_hold = kin.fk(q_hold)
    p_del, R_del = kin.fk(q_del)
    p_lift, R_lift = kin.fk(tr_lift[-1])
    try:
        tr_to_hold = _line_ik(kin, tr_lift[-1], p_lift, R_lift, p_hold, R_hold, steps=40)
    except RuntimeError:
        tr_to_hold = _interp_joints(tr_lift[-1], q_hold, 45)
    try:
        tr_to_del = _line_ik(kin, tr_to_hold[-1], *kin.fk(tr_to_hold[-1]), p_del, R_del, steps=40)
    except RuntimeError:
        tr_to_del = _interp_joints(tr_to_hold[-1], q_del, 45)

    segments = [
        ("1_drink_gaze", np.tile(q_gaze, (5, 1)), 255.0, 0.4),
        ("2_above_pre", _interp_joints(q_gaze, q_above, 35), 255.0, 1.4),
        ("3_pre", tr_down, 255.0, 0.9),
        ("4_inside_handle", tr_in, 255.0, 1.0),
        ("5_open_grip", np.tile(tr_up_in[-1], (10, 1)), 0.0, 0.9),   # open inside handle loop!
        ("6_lift_mug", tr_lift, 0.0, 1.4),                           # lift mug off table!
        ("7_drink_hold", tr_to_hold, 0.0, 1.8),
        ("8_drink_deliver", tr_to_del, 0.0, 1.8),
        ("9_return_above", tr_to_del[::-1], 0.0, 1.8),
        ("9b_back_lifted", tr_to_hold[::-1], 0.0, 1.8),
        ("10_put_down", tr_lift[::-1], 0.0, 1.4),
        ("11_release", np.tile(tr_up_in[-1], (10, 1)), 255.0, 0.8),
        ("12_back_out", tr_in[::-1], 255.0, 1.0),
    ]

    mug_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mug_origin")

    def probe(_m, _d, _phase):
        mz = float(_d.site_xpos[mug_sid][2])
        return f"mug_z={mz:.3f}m (table={tz:.3f}m, clr={(mz - 0.05 - tz)*1000:+.0f}mm)"

    allowed = {
        ("2f85_", "mug_"),
        ("mug_", "table"),
        ("mebot_", "mebot_"),
        ("mebot_", "table"),
    }
    return run_segments(
        m, d, kin, segments,
        out_dir / "drinking_cycle.mp4",
        out_dir / "keyframes_drinking",
        allowed,
        "FLATBOT 0.1.5 — FULL DRINKING CYCLE (DYNAMIC MUG HANDLE GRASP)",
        {"1_drink_gaze", "4_inside_handle", "6_lift_mug", "8_drink_deliver", "10_put_down"},
        extra_probe=probe,
    )


# ------------------------------------------------------------------ Scenario D: snorlax_1113 vs 0.7.1 comparison sheet
def render_snorlax_comparison(
    kin: Chain, ramms_sim: Path, curobo_dir: Path, snorlax_dir: Path, poses_dir: Path, out_dir: Path
) -> dict:
    spec = SiteSpec(bowl_xy=(0.50, -0.10))
    xml = build_dynamic_mjcf("compare", out_dir / "flatbot_compare.xml", ramms_sim, curobo_dir, spec)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    wc = WorldCollider.from_curobo_dir(kin, curobo_dir)
    from rammp_feeding.certify import task_boxes
    tboxes = task_boxes(spec, include_bowl=True, include_stand=True, include_table=True)

    arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]
    r = mujoco.Renderer(m, 360, 480)
    f_hd = _font(16)
    f_sm = _font(13)

    sheet = Image.new("RGB", (480 * 3 + 40, 360 * 2 + 120), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 12), "REAL SNORLAX (2026-11-13) vs CERTIFIED 0.7.1 POSES ON 11-19 FLATBOT (29.5in table, 14.5in fork)", fill=(245, 248, 252), font=f_hd)

    report = {}
    for row, (src_label, pdir) in enumerate([("SNORLAX 11-13", snorlax_dir), ("CERTIFIED 0.7.1", poses_dir)]):
        for col, pname in enumerate(["home", "overlook", "deliver"]):
            q = np.array(json.loads((pdir / f"{pname}.json").read_text())["joints_deg"], float)
            mujoco.mj_resetData(m, d)
            for idx, adr in enumerate(arm_qadr):
                d.qpos[adr] = math.radians(q[idx])
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera="overview")
            tile = Image.fromarray(r.render())
            td = ImageDraw.Draw(tile)

            aclr, ahit = wc.arm_clearance(q, tboxes)
            uclr, uhit = wc.utensil_clearance(q, spec.utensil_spheres(), tboxes)
            marg = margin_deg(kin, q)
            ok = (aclr > 0) and (uclr > 0) and (marg >= CUROBO_MARGIN_DEG)
            banner = (30, 145, 75) if ok else (190, 40, 40)
            td.rectangle([0, 0, 480, 44], fill=banner)
            td.text((8, 4), f"{src_label} — {pname.upper()}  [{'PASS' if ok else 'FAIL'}]", fill=(255, 255, 255), font=f_sm)
            td.text((8, 23), f"arm={aclr*1000:+.1f}mm  utensil={uclr*1000:+.1f}mm  j_marg={marg:.1f}deg", fill=(255, 255, 255), font=f_sm)
            sheet.paste(tile, (10 + col * 490, 50 + row * 380))
            report[f"{src_label}_{pname}"] = dict(
                ok=ok, arm_clr_mm=round(aclr * 1000, 1), arm_hit=ahit,
                ut_clr_mm=round(uclr * 1000, 1), ut_hit=uhit, j_margin_deg=round(marg, 1),
            )
    r.close()
    out_png = out_dir / "snorlax_1113_vs_071.png"
    sheet.save(out_png)
    return dict(image=str(out_png), results=report)


# ------------------------------------------------------------------ Scenario E: Parallel Table-Height & Jitter Sweep
def _eval_table_bowl(args):
    urdf_text, curobo_dir_str, tz, bx, by = args
    kin = Chain(urdf_text)
    wc = WorldCollider.from_curobo_dir(kin, Path(curobo_dir_str))
    spec = SiteSpec(table_z=tz, bowl_xy=(bx, by))
    res = certify_overlook(kin, wc, spec)
    return dict(
        table_z=tz, bowl_xy=[bx, by],
        ok=bool(res.get("ok")),
        tilt_deg=res.get("tilt_deg"),
        worst_chain_margin_deg=res.get("worst_chain_margin_deg"),
        reason=res.get("reason"),
    )


def _eval_holder(args):
    urdf_text, curobo_dir_str, tz, dx, dy, dz = args
    kin = Chain(urdf_text)
    wc = WorldCollider.from_curobo_dir(kin, Path(curobo_dir_str))
    base = SiteSpec().holder_at
    spec = SiteSpec(table_z=tz, holder_at=(base[0] + dx, base[1] + dy, base[2] + dz))
    res = certify_fork_holder(kin, wc, spec)
    return dict(
        table_z=tz, dxyz=[dx, dy, dz],
        ok=bool(res.get("ok")),
        max_lift_m=res.get("max_reachable_lift_m"),
        reason=res.get("reason"),
    )


def run_sweep(urdf_path: Path, curobo_dir: Path, out_dir: Path) -> dict:
    urdf_text = urdf_path.read_text()
    cdir = str(curobo_dir)
    # 1. Table height x bowl grid (includes z=0.229 floor model AND z=0.290 from snorlax_views/view_labelled.jpg!)
    table_zs = [0.229, 0.245, 0.260, 0.275, 0.290, 0.295]
    bowl_pts = [
        (0.46, -0.10), (0.50, -0.10), (0.54, -0.10), (0.58, -0.10),
        (0.50, -0.02), (0.50, -0.18), (0.54, -0.02), (0.54, -0.18),
    ]
    tb_jobs = [(urdf_text, cdir, tz, bx, by) for tz in table_zs for (bx, by) in bowl_pts]
    # 2. Holder jitter around (0.566, -0.224, 0.377) at table_z=0.229 and 0.290
    h_jobs = [
        (urdf_text, cdir, tz, dx, dy, dz)
        for tz in (0.229, 0.290)
        for dx in (-0.03, 0.0, 0.03)
        for dy in (-0.03, 0.0, 0.03)
        for dz in (-0.02, 0.0, 0.02)
    ]

    workers = min(16, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        tb_res = list(ex.map(_eval_table_bowl, tb_jobs))
        h_res = list(ex.map(_eval_holder, h_jobs))

    # Summarize per table_z
    by_tz = {}
    for tz in table_zs:
        rows = [r for r in tb_res if r["table_z"] == tz]
        passed = [r for r in rows if r["ok"]]
        best = max(passed, key=lambda r: r["worst_chain_margin_deg"] or 0.0) if passed else None
        by_tz[f"{tz:.3f}"] = dict(
            pass_count=len(passed),
            total=len(rows),
            passing_bowls=[r["bowl_xy"] for r in passed],
            best_bowl=best["bowl_xy"] if best else None,
            best_tilt_deg=best["tilt_deg"] if best else None,
            best_margin_deg=best["worst_chain_margin_deg"] if best else None,
        )

    h_pass = sum(1 for r in h_res if r["ok"])
    lifts = [r["max_lift_m"] for r in h_res if r.get("max_lift_m") is not None]
    summary = dict(
        table_height_envelope=by_tz,
        holder_jitter_pass=f"{h_pass}/{len(h_res)}",
        holder_min_max_lift_m=[round(min(lifts), 3), round(max(lifts), 3)] if lifts else None,
        table_bowl_rows=tb_res,
        holder_rows=h_res,
    )
    (out_dir / "sweep_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_camera_check(
    kin: Chain, ramms_sim: Path, curobo_dir: Path, poses_dir: Path, drink_poses_dir: Path, out_dir: Path
) -> dict:
    """Verify OAK-D Pro wrist-camera stream & segmentation visibility at all 4 perception poses:
      1. fork_look  -> segments black fork handle top opening
      2. overlook   -> segments blue bowl / clear cup + food cube
      3. drink_gaze -> segments black Cup Assembly + Universal Cup Holder v3 handle
      4. deliver    -> segments seated user torso/mouth head-on
    """
    drink_root = Path(drink_poses_dir).resolve().parent.parent
    if str(drink_root) not in sys.path:
        sys.path.insert(0, str(drink_root))
    from rammp_drinking.certify import DrinkSpec

    dspec = DrinkSpec()
    P = dspec.grasp_poses()
    pad_mid = P["inside_top"][0] + P["inside_top"][1] @ np.array([0.0, 0.0, 0.036])
    mug_pos = (float(pad_mid[0] + 0.067), float(pad_mid[1]))

    spec_feed = SiteSpec(bowl_xy=(0.50, -0.10))
    hx, hy, hz = spec_feed.holder_at
    tip_delta = 0.036 - float(spec_feed.fingertips_in_tool[2])

    cases = [
        ("1. FORK LOOK (SAM3: black rectangular opening)", "fork_pick", SiteSpec(holder_at=(hx, hy, hz - tip_delta)),
         poses_dir / "fork_look.json", ("fork_", "holder_"), None),
        ("2. BOWL OVERLOOK (SAM3: bowl + food)", "feeding_bite", spec_feed,
         poses_dir / "overlook.json", ("food_geom", "cup_", "blue_bowl"), None),
        ("3. DRINK GAZE (SAM3: black cup handle)", "drinking", SiteSpec(),
         drink_poses_dir / "drink_gaze.json", ("cad_cup_holder", "mug_handle", "cad_cup_body"), mug_pos),
        ("4. DELIVERY LOOK (MediaPipe: face & mouth)", "feeding_bite", spec_feed,
         poses_dir / "deliver.json", ("mebot_person_torso",), None),
    ]

    W, H = 640, 480
    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    f_hd = _font(15)
    f_sm = _font(13)
    sheet = Image.new("RGB", (W * 2 + 30, H * 2 + 100), (16, 18, 24))
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text((16, 12), "OAK-D PRO WRIST CAMERA STREAM & SEGMENTATION VERIFICATION (REAL CAD + FLATBOT 0.7.1)", fill=(245, 248, 252), font=f_hd)

    results = {}
    for idx, (label, scen, sp, pose_file, target_prefixes, mpos) in enumerate(cases):
        xml = build_dynamic_mjcf(scen, out_dir / f"_camcheck_{idx}.xml", ramms_sim, curobo_dir, sp,
                                 **({"mug_pos": mpos} if mpos is not None else {}))
        m = mujoco.MjModel.from_xml_path(str(xml))
        d = mujoco.MjData(m)
        arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]
        q = np.array(json.loads(pose_file.read_text())["joints_deg"], float)
        mujoco.mj_resetData(m, d)
        for i, adr in enumerate(arm_qadr):
            d.qpos[adr] = math.radians(q[i])
        d.ctrl[:7] = np.radians(q)
        d.ctrl[7] = 255.0
        for _ in range(80):
            mujoco.mj_step(m, d)

        r = mujoco.Renderer(m, H, W)
        r.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
        seg = r.render()
        r.close()

        # Extract segmentation mask for target geoms
        target_ids = {
            gid for gid in range(m.ngeom)
            if any((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(pfx) for pfx in target_prefixes)
        }
        is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = is_geom & np.isin(seg[:, :, 0], list(target_ids))
        n_px = int(mask.sum())

        # Tint segmented pixels cyan/lime & draw bounding box + centroid crosshair
        vis = rgb.astype(np.float32)
        if n_px > 0:
            vis[mask] = 0.55 * vis[mask] + 0.45 * np.array([40.0, 235.0, 140.0])
        im = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        cx = cy = None
        if n_px > 0:
            ys, xs = np.where(mask)
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            cx, cy = float(xs.mean()), float(ys.mean())
            dr.rectangle([x0, y0, x1, y1], outline=(50, 245, 145), width=2)
            dr.line([(cx - 12, cy), (cx + 12, cy)], fill=(255, 220, 40), width=2)
            dr.line([(cx, cy - 12), (cx, cy + 12)], fill=(255, 220, 40), width=2)
        ok = n_px >= 400
        banner = (28, 140, 72) if ok else (190, 45, 45)
        dr.rectangle([0, 0, W, 42], fill=banner)
        dr.text((8, 4), f"{label}  [{'VISIBLE' if ok else 'MISSING'}]", fill=(255, 255, 255), font=f_sm)
        dr.text((8, 22), f"segmented={n_px} px ({100.0*n_px/(W*H):.1f}% frame)  centroid=({cx:.0f},{cy:.0f})" if cx is not None else "segmented=0 px",
                fill=(245, 250, 255), font=f_sm)
        col, row = idx % 2, idx // 2
        sheet.paste(im, (10 + col * (W + 10), 48 + row * (H + 10)))
        results[pose_file.stem] = dict(ok=ok, segmented_px=n_px, pct_frame=round(100.0 * n_px / (W * H), 2),
                                       centroid_px=[round(cx, 1), round(cy, 1)] if cx is not None else None)

    out_png = out_dir / "wrist_camera_stream_check.png"
    sheet.save(out_png)
    return dict(image=str(out_png), views=results)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Closed-loop flatbot MuJoCo rollouts + GPU EGL renders + sweep.")
    ap.add_argument("--ramms-sim", type=Path, required=True)
    ap.add_argument("--curobo-dir", type=Path, required=True)
    ap.add_argument("--urdf", type=Path, default=ROOT / "tests/arm_flatbot.urdf")
    ap.add_argument("--poses-dir", type=Path, default=ROOT / "tests/poses_flatbot")
    ap.add_argument("--drink-poses-dir", type=Path, required=True)
    ap.add_argument("--snorlax-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out/sim/flatbot_rollout"))
    ap.add_argument("--only", choices=("all", "fork", "feeding", "drinking", "compare", "sweep", "camera"), default="all")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kin = Chain(args.urdf.read_text())
    t0 = time.time()
    out: dict = {}

    if args.only in ("all", "compare"):
        print("[1/6] Rendering snorlax_1113 vs 0.7.1 comparison...")
        out["compare"] = render_snorlax_comparison(kin, args.ramms_sim, args.curobo_dir, args.snorlax_dir, args.poses_dir, args.out_dir)
    if args.only in ("all", "camera"):
        print("[2/6] Checking OAK-D Pro wrist-camera stream & segmentation across all 4 looks...")
        out["camera_check"] = run_camera_check(kin, args.ramms_sim, args.curobo_dir, args.poses_dir, args.drink_poses_dir, args.out_dir)
    if args.only in ("all", "fork"):
        print("[3/6] Running dynamic fork pick & put-back rollout...")
        out["fork_pick"] = run_fork_pick(kin, args.ramms_sim, args.curobo_dir, args.poses_dir, args.out_dir)
    if args.only in ("all", "feeding"):
        print("[4/6] Running full feeding bite rollout...")
        out["feeding_bite"] = run_feeding_bite(kin, args.ramms_sim, args.curobo_dir, args.poses_dir, args.out_dir)
    if args.only in ("all", "drinking"):
        print("[5/6] Running dynamic drinking cycle rollout...")
        out["drinking"] = run_drinking_cycle(kin, args.ramms_sim, args.curobo_dir, args.drink_poses_dir, args.out_dir)
    if args.only in ("all", "sweep"):
        print("[6/6] Running parallel table_z (0.229..0.295 m) & holder jitter sweep...")
        out["sweep"] = run_sweep(args.urdf, args.curobo_dir, args.out_dir)

    out["elapsed_s"] = round(time.time() - t0, 1)
    (args.out_dir / "rollout_summary.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {args.out_dir / 'rollout_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
