"""Flatbot MuJoCo digital twin builder & pose/trajectory verifier.

Combines:
  - flatbot's exact 30-deg forward mount + 14 mm Kinova sensor puck (tests/arm_flatbot.urdf),
  - flatbot's real MEBot chair/seat/person/floor collision layers and wrist-camera spheres
    (rammp-deployments/december_2026/config/robots/flatbot/curobo/),
  - optional ramms-sim Kinova Gen3 + Robotiq 2F-85 meshes & gripper tendons
    (https://github.com/rammp-org/ramms-sim -> mujoco/gen3_2f85/gen3_2f85_fixed.xml),
  - current flatbot feeding scene: 29.5 in table (z=0.229), blue bowl + clear cup (r=0.045, h=0.08),
    black-box top holder (24x58 mm opening, 38.1 mm deep at (0.566, -0.224, 0.377)), 14.5 in fork, OAK-D Pro wrist cam.

Usage (run on Jetson / GPU host, not on laptop):
  python3 sim/flatbot_mujoco.py --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo \
      --out out/sim/flatbot_twin.xml [--ramms-sim /path/to/ramms-sim] [--verify-poses tests/poses_flatbot]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rammp_feeding.certify import SiteSpec
from rammp_feeding.geometry import matrix_quat, quat_matrix, rpy_matrix
from rammp_feeding.kinematics import Chain


def _fmt(vals) -> str:
    return " ".join("%.6f" % float(v) for v in vals)


def _mj_quat_wxyz(R: np.ndarray) -> str:
    qx, qy, qz, qw = matrix_quat(R)
    return _fmt([qw, qx, qy, qz])


def _layer_geoms(curobo_dir: Path | None) -> list[str]:
    """Emit MuJoCo box geoms for flatbot's MEBot platform, seat, person, and floor layers (in arm_mount)."""
    if curobo_dir is None:
        return []
    colors = {
        "platform": "0.28 0.30 0.34 1",
        "seat": "0.20 0.25 0.35 1",
        "person": "0.75 0.58 0.45 0.45",
        "floor": "0.85 0.85 0.87 1",
    }
    lines: list[str] = []
    for name in ("platform", "seat", "person", "floor"):
        p = Path(curobo_dir) / ("layer_mebot_%s.yaml" % name)
        if not p.exists():
            continue
        data = yaml.safe_load(p.read_text()) or {}
        rgba = colors[name]
        for o in data.get("obstacles") or []:
            pos = o["position"]
            half = [float(v) / 2.0 for v in o["dims"]]
            rpy = o.get("rpy_deg", [0.0, 0.0, 0.0])
            R = rpy_matrix(*np.radians(rpy))
            lines.append(
                '    <geom name="mebot_%s_%s" type="box" pos="%s" quat="%s" size="%s" rgba="%s" contype="1" conaffinity="1"/>'
                % (name, o["name"], _fmt(pos), _mj_quat_wxyz(R), _fmt(half), rgba)
            )
    return lines


def _scene_geoms(spec: SiteSpec) -> list[str]:
    """Emit table, hollow 12-wall clear cup, food piece, and hollow 4-wall black-box top holder."""
    lines: list[str] = []
    tx = [max(spec.table_x[0], 0.15), spec.table_x[1]]
    ty = list(spec.table_y)
    lines.append(
        '    <geom name="table" type="box" pos="%s" size="%s" rgba="0.62 0.48 0.34 1" contype="1" conaffinity="1"/>'
        % (_fmt([sum(tx) / 2, sum(ty) / 2, spec.table_z - 0.025]),
           _fmt([(tx[1] - tx[0]) / 2, (ty[1] - ty[0]) / 2, 0.025]))
    )
    # Clear cup inside blue bowl (hollow 12-wall cylinder)
    bx, by = spec.bowl_xy
    tz, bh, r, fl = spec.table_z, spec.bowl_height, spec.bowl_radius, spec.bowl_floor_above_table
    lines.append(
        '    <geom name="cup_floor" type="cylinder" pos="%s" size="%.5f %.5f" rgba="0.25 0.45 0.85 0.65"/>'
        % (_fmt([bx, by, tz + fl / 2]), r, fl / 2)
    )
    for k in range(12):
        a = 2 * math.pi * k / 12
        R = rpy_matrix(0.0, 0.0, a)
        lines.append(
            '    <geom name="cup_wall_%d" type="box" pos="%s" quat="%s" size="0.003 %.5f %.5f" rgba="0.70 0.85 0.98 0.40"/>'
            % (k, _fmt([bx + r * math.cos(a), by + r * math.sin(a), tz + bh / 2]),
               _mj_quat_wxyz(R), r * math.tan(math.pi / 12) + 0.002, bh / 2)
        )
    # Food cube inside cup
    lines.append(
        '    <geom name="food_piece" type="box" pos="%s" size="0.012 0.012 %.5f" rgba="0.85 0.25 0.20 1"/>'
        % (_fmt([bx, by, tz + fl + spec.food_height_m / 2]), spec.food_height_m / 2)
    )
    # Black-box top holder: 4 hollow walls around 24x58 mm opening, 38.1 mm deep
    hx, hy, hz = spec.holder_at
    ow, ol, od = 0.024, 0.058, 0.0381
    wall = 0.008
    Rh = rpy_matrix(0.0, 0.0, math.radians(spec.holder_yaw_deg))
    lines.append('    <body name="fork_holder" pos="%s" quat="%s">' % (_fmt([hx, hy, hz]), _mj_quat_wxyz(Rh)))
    lines.append('      <geom name="holder_floor" type="box" pos="0 0 %.5f" size="%.5f %.5f 0.004" rgba="0.12 0.12 0.14 1"/>'
                 % (-od - 0.004, ol / 2 + wall, ow / 2 + wall))
    for sgn, nm in ((-1, "n"), (1, "p")):
        lines.append('      <geom name="holder_long_%s" type="box" pos="0 %.5f %.5f" size="%.5f %.5f %.5f" rgba="0.12 0.12 0.14 1"/>'
                     % (nm, sgn * (ow / 2 + wall / 2), -od / 2, ol / 2 + wall, wall / 2, od / 2))
        lines.append('      <geom name="holder_short_%s" type="box" pos="%.5f 0 %.5f" size="%.5f %.5f %.5f" rgba="0.12 0.12 0.14 1"/>'
                     % (nm, sgn * (ol / 2 + wall / 2), -od / 2, wall / 2, ow / 2, od / 2))
    lines.append('    </body>')
    # Seated mouth marker (visual only, non-colliding)
    lines.append('    <site name="user_mouth" pos="%s" size="0.018" rgba="0.95 0.30 0.30 0.9"/>' % _fmt(spec.mouth))
    return lines


def _build_primitive_arm(urdf: Path, curobo_dir: Path | None, spec: SiteSpec, attach_fork: bool) -> tuple[list[str], list[str]]:
    """Build exact-kinematics flatbot arm body tree from URDF + cuRobo collision spheres (zero external meshes)."""
    kin = Chain(urdf)
    spheres: dict[str, list[dict]] = {}
    if curobo_dir is not None and (Path(curobo_dir) / "robot.yaml").exists():
        data = yaml.safe_load((Path(curobo_dir) / "robot.yaml").read_text())
        spheres = data.get("robot_cfg", {}).get("kinematics", {}).get("collision_spheres") or {}

    def emit_body(link: str, indent: int) -> list[str]:
        pad = " " * indent
        out: list[str] = []
        for idx, s in enumerate(spheres.get(link) or []):
            rgba = "0.18 0.18 0.22 1" if link == "arm_robotiq_85_base_link" and s["center"][1] > 0.04 else "0.75 0.78 0.82 1"
            out.append('%s<geom name="%s_sp%d" type="sphere" pos="%s" size="%.5f" rgba="%s" contype="2" conaffinity="1"/>'
                       % (pad, link, idx, _fmt(s["center"]), float(s["radius"]), rgba))
        if link == "arm_tool_frame":
            out.append('%s<site name="tool_frame" pos="0 0 0" size="0.01" rgba="0.2 0.9 0.2 1"/>' % pad)
            # OAK-D Pro wrist camera site (MuJoCo camera looks down -Z; optical +Z -> rotate 180 deg about X)
            R_cam = quat_matrix(spec.cam_quat_xyzw) @ np.diag([1.0, -1.0, -1.0])
            out.append('%s<camera name="wrist_camera" pos="%s" quat="%s" fovy="55"/>'
                       % (pad, _fmt(spec.cam_in_tool_m), _mj_quat_wxyz(R_cam)))
            if attach_fork:
                tip = spec.tip_in_tool
                out.append('%s<site name="fork_tip" pos="%s" size="0.008" rgba="0.95 0.80 0.15 1"/>' % (pad, _fmt(tip)))
                out.append('%s<geom name="fork_shaft" type="capsule" fromto="0 0 0.05 %s" size="0.006" rgba="0.85 0.85 0.9 1" contype="2" conaffinity="1"/>'
                           % (pad, _fmt(tip)))
        for j in kin._by_parent.get(link, ()):
            T = j.origin
            out.append('%s<body name="%s" pos="%s" quat="%s">'
                       % (pad, j.child, _fmt(T[:3, 3]), _mj_quat_wxyz(T[:3, :3])))
            out.append('%s  <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>' % pad)
            if j.name in kin._arm_index:
                i = kin._arm_index[j.name]
                lim = (' limited="true" range="%.6f %.6f"' % tuple(math.radians(v) for v in kin.limits[i])
                       if i in kin.limits else "")
                out.append('%s  <joint name="%s" type="hinge" axis="%s"%s damping="1.0"/>'
                           % (pad, j.name, _fmt(j.axis), lim))
            out.extend(emit_body(j.child, indent + 2))
            out.append('%s</body>' % pad)
        return out

    body_lines = ['    <body name="%s" pos="0 0 0">' % kin.base] + emit_body(kin.base, 6) + ['    </body>']
    act_lines = ['    <position name="act_%s" joint="%s" kp="500"/>' % (j.name, j.name) for j in kin.arm]
    return body_lines, act_lines


def _build_ramms_sim_arm(ramms_sim_dir: Path, out_dir: Path, spec: SiteSpec, attach_fork: bool) -> dict[str, list[str]]:
    """Splice ramms-sim's gen3_2f85_fixed.xml onto flatbot's 30-deg tilted arm_mount with +14 mm sensor puck."""
    arm_xml = Path(ramms_sim_dir) / "mujoco" / "gen3_2f85" / "gen3_2f85_fixed.xml"
    if not arm_xml.exists():
        raise FileNotFoundError("ramms-sim arm MJCF not found: %s" % arm_xml)
    arm = ET.parse(arm_xml).getroot()
    # Rewrite relative mesh paths so out_xml resolves ramms-sim's STL assets cleanly
    for el in arm.iter("mesh"):
        if "file" in el.attrib:
            src = (arm_xml.parent / el.attrib["file"]).resolve()
            el.set("file", str(src))
    # Tilt base_link +30 deg about Y (flatbot mount.yaml: rpy_deg [0, 30, 0])
    base = arm.find("worldbody/body")
    assert base is not None
    R30 = rpy_matrix(0.0, math.radians(30.0), 0.0)
    base.set("quat", _mj_quat_wxyz(R30))
    # Shift Robotiq 2F-85 mount +14 mm outward (bracelet_link -Z) for Kinova sensor puck (flatbot arm_kinematics.json)
    for b in arm.iter("body"):
        if b.get("name") == "2f85_base_mount":
            pos = [float(v) for v in (b.get("pos") or "0 0 0").split()]
            pos[2] -= 0.014
            b.set("pos", _fmt(pos))
            # arm_tool_frame is at 0.061525 + 0.134 = 0.195525 from bracelet; 2f85_base_mount is at 0.068525 + 0.014 = 0.082525
            tf = ET.SubElement(b, "body", name="arm_tool_frame", pos="0 0 0.113")
            ET.SubElement(tf, "site", name="tool_frame", pos="0 0 0", size="0.01", rgba="0.2 0.9 0.2 1")
            R_cam = quat_matrix(spec.cam_quat_xyzw) @ np.diag([1.0, -1.0, -1.0])
            ET.SubElement(tf, "camera", name="wrist_camera", pos=_fmt(spec.cam_in_tool_m),
                          quat=_mj_quat_wxyz(R_cam), fovy="55")
            if attach_fork:
                tip = spec.tip_in_tool
                ET.SubElement(tf, "site", name="fork_tip", pos=_fmt(tip), size="0.008", rgba="0.95 0.8 0.15 1")
                ET.SubElement(tf, "geom", name="fork_shaft", type="capsule", fromto="0 0 0.05 " + _fmt(tip),
                              size="0.006", rgba="0.85 0.85 0.9 1")
            break

    def block(tag: str) -> list[str]:
        out = []
        for parent in arm.findall(tag):
            for ch in list(parent):
                ET.indent(ch, space="  ", level=2)
                out.append("    " + ET.tostring(ch, encoding="unicode").strip())
        return out

    ET.indent(base, space="  ", level=2)
    return dict(
        default=block("default"),
        asset=block("asset"),
        body=["    " + ET.tostring(base, encoding="unicode").strip()],
        contact=block("contact"),
        equality=block("equality"),
        tendon=block("tendon"),
        actuator=block("actuator"),
    )


def build_mjcf(out_xml: Path, urdf: Path, curobo_dir: Path | None, spec: SiteSpec,
               ramms_sim_dir: Path | None = None, attach_fork: bool = True) -> Path:
    """Write a complete MuJoCo MJCF for flatbot (either splicing ramms-sim meshes or standalone primitives)."""
    out_xml = Path(out_xml)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    mebot = _layer_geoms(curobo_dir)
    scene = _scene_geoms(spec)

    if ramms_sim_dir is not None:
        parts = _build_ramms_sim_arm(ramms_sim_dir, out_xml.parent, spec, attach_fork)
        xml_lines = [
            '<mujoco model="flatbot_feeding_ramms_sim">',
            '  <compiler angle="radian"/>',
            '  <option impratio="10" integrator="implicitfast" cone="elliptic"/>',
            '  <default>', *parts["default"], '  </default>',
            '  <asset>', *parts["asset"], '  </asset>',
            '  <worldbody>',
            '    <light pos="0.5 -0.2 1.8" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>',
            *parts["body"], *mebot, *scene,
            '  </worldbody>',
            '  <contact>', *parts["contact"], '  </contact>',
            '  <equality>', *parts["equality"], '  </equality>',
            '  <tendon>', *parts["tendon"], '  </tendon>',
            '  <actuator>', *parts["actuator"], '  </actuator>',
            '</mujoco>',
        ]
    else:
        body, act = _build_primitive_arm(urdf, curobo_dir, spec, attach_fork)
        xml_lines = [
            '<mujoco model="flatbot_feeding_standalone">',
            '  <compiler angle="radian"/>',
            '  <option gravity="0 0 -9.81" integrator="implicitfast"/>',
            '  <worldbody>',
            '    <light pos="0.5 -0.2 1.8" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>',
            *body, *mebot, *scene,
            '  </worldbody>',
            '  <actuator>', *act, '  </actuator>',
            '</mujoco>',
        ]
    out_xml.write_text("\n".join(xml_lines) + "\n")
    return out_xml


def verify_poses_in_mujoco(mjcf_path: Path, poses_dir: Path) -> bool:
    """Load MJCF in MuJoCo and check contact-free kinematics for every pose JSON in poses_dir."""
    import mujoco  # imported lazily so building MJCF requires no MuJoCo install

    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    d = mujoco.MjData(m)
    joint_names = ["arm_joint_%d" % i for i in range(1, 8)]
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint_names[0]) < 0:
        joint_names = ["joint_%d" % i for i in range(1, 8)]
    all_ok = True
    for p in sorted(Path(poses_dir).glob("*.json")):
        info = json.loads(p.read_text())
        if "joints_deg" not in info:
            continue
        q_rad = np.radians(info["joints_deg"])
        mujoco.mj_resetData(m, d)
        for jn, val in zip(joint_names, q_rad):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            d.qpos[m.jnt_qposadr[jid]] = val
        mujoco.mj_forward(m, d)
        contacts = []
        for k in range(d.ncon):
            c = d.contact[k]
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or str(c.geom1)
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or str(c.geom2)
            # Ignore expected base-link contacts, or fork_shaft at fork_look (gripper is empty before picking up fork)
            if g1.startswith("arm_base_link") or g2.startswith("arm_base_link"):
                continue
            if (p.stem == "fork_look" or p.stem.startswith("drink_")) and ("fork_shaft" in (g1, g2)):
                continue
            if c.dist < -0.001:
                contacts.append((g1, g2, round(1000 * c.dist, 1)))
        ok = len(contacts) == 0
        all_ok = all_ok and ok
        tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fork_tip")
        tip_str = ("tip=%s" % np.round(d.site_xpos[tip_id], 3).tolist()) if tip_id >= 0 else ""
        print("  [MUJOCO %s] %-12s %s  penetrations=%s" % ("PASS" if ok else "FAIL", p.stem, tip_str, contacts))
    return all_ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & verify flatbot MuJoCo digital twin.")
    ap.add_argument("--urdf", type=Path, default=Path("tests/arm_flatbot.urdf"))
    ap.add_argument("--curobo-dir", type=Path, default=None)
    ap.add_argument("--ramms-sim", type=Path, default=None, help="Path to local rammp-org/ramms-sim checkout")
    ap.add_argument("--out", type=Path, default=Path("out/sim/flatbot_twin.xml"))
    ap.add_argument("--no-fork", action="store_true")
    ap.add_argument("--verify-poses", type=Path, default=None)
    args = ap.parse_args(argv)

    spec = SiteSpec()
    xml = build_mjcf(args.out, args.urdf, args.curobo_dir, spec, args.ramms_sim, attach_fork=not args.no_fork)
    print("Wrote flatbot MuJoCo model -> %s" % xml)
    if args.verify_poses is not None:
        return 0 if verify_poses_in_mujoco(xml, args.verify_poses) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
