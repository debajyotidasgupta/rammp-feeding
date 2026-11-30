"""Offline Pose & Task-Chain Certifier for RAMMP feeding (flatbot, gen_1_5, dojo, or any Kinova Gen3 URDF).

Instead of discovering safe poses by jogging a real arm near a person, this module takes:
  - the robot URDF (arm_tool_frame read directly: 0.120 m without puck, 0.134 m with sensor_puck),
  - optional cuRobo robot.yaml (all arm, gripper, and wrist-camera collision spheres) and static world layers
    (e.g. MEBot platform, seat, person, floor from rammp-deployments/december_2026/config/robots/flatbot/curobo/),
  - the site geometry (table height/extent, bowl/cup size & centre, fork length, top/side holder pose, user mouth),
and synthesizes & certifies:
  1. home       -- fork level (or vertical), clear of MEBot/table, margin >= min_margin_deg (> cuRobo's 0.1 rad margin)
  2. overlook   -- camera down over cup + ENTIRE continuous chain (over -> plunge -> scoop -> lift) across a food grid,
                   checking cup-rim clearance, arm/camera/utensil collision, and cuRobo-safe lift end margin
  3. deliver    -- head-on look straight in front of mouth, clear of MEBot person/seat, margin >= min_margin_deg
                   (eliminating J6 near -120 deg), + straight approach/retract across a 3D mouth perturbation grid
  4. fork_look  -- top/side holder look + continuous hover -> in -> lift chain, reporting exact max reachable lift

Run standalone:
  python3 -m rammp_feeding.certify --urdf tests/arm_flatbot.urdf \
      --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo \
      --out-dir tests/poses_flatbot --sweep
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from rammp_feeding.geometry import (
    axis,
    max_step,
    quat_matrix,
    rot,
    rpy_matrix,
    sphere_box_clearance,
)
from rammp_feeding.kinematics import Chain

CUROBO_MARGIN_DEG = math.degrees(0.1)  # cuRobo refuses starts/goals within 0.1 rad (5.73 deg) of a joint limit


@dataclass
class Box:
    name: str
    position: np.ndarray        # (3,) base frame
    dims: np.ndarray            # (3,) full extents
    rpy_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def R(self) -> np.ndarray:
        return rpy_matrix(*np.radians(self.rpy_deg))


@dataclass
class SiteSpec:
    """Complete physical geometry of a site (defaults match current flatbot / snorlax handover)."""
    name: str = "flatbot"
    user_side: str = "-y"                                       # -y on flatbot (arm on user's left), +y on dojo
    table_z: float = 0.229                                      # 29.5 in table above flatbot floor (-0.5207 m)
    table_x: tuple[float, float] = (0.50, 1.00)
    table_y: tuple[float, float] = (-0.60, 0.40)
    bowl_xy: tuple[float, float] = (0.54, -0.05)
    bowl_radius: float = 0.045                                  # clear cup inside blue bowl
    bowl_height: float = 0.08
    bowl_floor_above_table: float = 0.005
    min_tip_above_table: float = 0.127                          # 5 in height rule
    min_tip_above_bowl: float = 0.025
    # Wrist camera (OAK-D Pro on flatbot sensor puck: flange z~0.0176 -> in 0.134 tool frame z~-0.1164)
    cam_in_tool_m: tuple[float, float, float] = (0.00565, 0.07312, -0.11641)
    cam_quat_xyzw: tuple[float, float, float, float] = (-0.003915, 0.010272, 0.999934, 0.003192)
    glass_to_optical_m: float = 0.008
    glass_to_tip_m: float = 0.285                               # 28.5 cm camera glass to fork tip (after lifting)
    glass_to_fingertips_m: float = 0.130                        # 5 1/8 in closed fingertips
    utensil_from_tool_m: tuple[float, float, float] = (0.0, 0.0, 0.05)
    utensil_radius_m: float = 0.017
    utensil_tip_radius_m: float = 0.025
    food_height_m: float = 0.025
    punch_floor_margin_m: float = 0.005
    scoop_rot_exp: float = 3.0
    scoop_lift_m: float = 0.04
    # Top black-box holder (handover p.2 & p.5; rim 0.148 m over table)
    holder_at: tuple[float, float, float] = (0.566, -0.224, 0.377)
    holder_yaw_deg: float = 0.0                                 # long axis direction in base frame
    holder_block_m: tuple[float, float, float] = (0.045, 0.085, 0.045)
    holder_above_m: float = 0.04
    holder_insert_m: float = 0.0265
    holder_lift_m: float = 0.07
    # Seated user mouth (flatbot: chair centreline y=-0.351, front of torso x=-0.203, mouth ~1.10 m off floor -> z~0.58)
    mouth: tuple[float, float, float] = (-0.18, -0.28, 0.58)
    delivery_stop_m: float = 0.08                               # 8 cm short of mouth (matches config/rammp.yaml)
    # Safety margins
    min_margin_deg: float = 8.0                                 # > cuRobo's 5.73 deg (0.1 rad) margin
    min_lift_margin_deg: float = 6.2                            # lift end state must also clear cuRobo's 0.1 rad margin
    min_j6_abs_deg: float = 8.0                                 # keep clear of wrist singularity (J6 ~ 0)
    world_padding_m: float = 0.02                               # cuRobo world_padding per side

    @property
    def y_sign(self) -> float:
        return -1.0 if self.user_side.strip().lower() in ("-y", "right", "right_of_arm") else 1.0

    @property
    def scoop_turn_deg(self) -> float:
        return 90.0 * self.y_sign

    @property
    def cam_rot(self) -> np.ndarray:
        return quat_matrix(self.cam_quat_xyzw)

    @property
    def tip_in_tool(self) -> np.ndarray:
        """Utensil tip in tool frame along the camera optical axis (zero lateral offset)."""
        d = self.glass_to_tip_m + self.glass_to_optical_m
        c = np.asarray(self.cam_in_tool_m, float)
        a = self.cam_rot[:, 2]
        return np.array([0.0, 0.0, (d + float(c @ a)) / float(a[2])])

    @property
    def fingertips_in_tool(self) -> np.ndarray:
        d = self.glass_to_fingertips_m + self.glass_to_optical_m
        c = np.asarray(self.cam_in_tool_m, float)
        a = self.cam_rot[:, 2]
        return np.array([0.0, 0.0, (d + float(c @ a)) / float(a[2])])

    def utensil_spheres(self, tip: np.ndarray | None = None, food: bool = False) -> np.ndarray:
        """(N, 4) array of [x, y, z, r] in tool frame."""
        a = np.asarray(self.utensil_from_tool_m, float)
        t = self.tip_in_tool if tip is None else np.asarray(tip, float)
        n = 5
        out = [[*(a + s * (t - a)), self.utensil_tip_radius_m if k == n - 1 else self.utensil_radius_m]
               for k, s in enumerate(np.linspace(0.0, 1.0, n))]
        if food:
            out.append([*(t - np.array([0.0, 0.0, 0.010])), 0.025])
        return np.array(out, float)


class WorldCollider:
    """Exact sphere-vs-OBB collision checker matching flatbot's cuRobo robot.yaml + MEBot layers + task world."""

    def __init__(self, kin: Chain, robot_yaml: Path | None = None, layer_yamls: Iterable[Path] = (),
                 world_padding_m: float = 0.02):
        self.kin = kin
        self.world_padding_m = float(world_padding_m)
        self.link_spheres: dict[str, np.ndarray] = {}
        self.sphere_buffer = 0.005
        if robot_yaml is not None and Path(robot_yaml).exists():
            data = yaml.safe_load(Path(robot_yaml).read_text())
            kcfg = data.get("robot_cfg", {}).get("kinematics", {})
            self.sphere_buffer = float(kcfg.get("collision_sphere_buffer", 0.005))
            for link, sps in (kcfg.get("collision_spheres") or {}).items():
                if sps:
                    arr = np.array([[*s["center"], float(s["radius"]) + self.sphere_buffer] for s in sps], float)
                    self.link_spheres[link] = arr
        self.static_boxes: list[Box] = []
        for p in layer_yamls:
            p = Path(p)
            if not p.exists():
                continue
            d = yaml.safe_load(p.read_text()) or {}
            layer = str(d.get("layer", p.stem))
            for o in d.get("obstacles") or []:
                self.static_boxes.append(Box(
                    name="%s/%s" % (layer, o["name"]),
                    position=np.array(o["position"], float),
                    dims=np.array(o["dims"], float),
                    rpy_deg=np.array(o.get("rpy_deg", [0.0, 0.0, 0.0]), float),
                ))

    @classmethod
    def from_curobo_dir(cls, kin: Chain, curobo_dir: Path | None, world_padding_m: float = 0.02) -> WorldCollider:
        if curobo_dir is None:
            return cls(kin, None, (), world_padding_m)
        d = Path(curobo_dir)
        robot_yaml = d / "robot.yaml"
        layers = [d / name for name in (
            "layer_mebot_platform.yaml",
            "layer_mebot_seat.yaml",
            "layer_mebot_person.yaml",
            "layer_mebot_floor.yaml",
        ) if (d / name).exists()]
        return cls(kin, robot_yaml if robot_yaml.exists() else None, layers, world_padding_m)

    def _pack_boxes(self, boxes: list[Box], pad: float, skip_prefixes: tuple[str, ...] = ()):
        kept = [b for b in boxes if not b.name.startswith(skip_prefixes)]
        if not kept:
            return np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), []
        c = np.array([b.position for b in kept], float)
        R = np.array([b.R for b in kept], float)
        h = np.array([b.dims / 2.0 + pad for b in kept], float)
        names = [b.name for b in kept]
        return c, R, h, names

    def arm_clearance(self, q, extra_boxes: list[Box] = (), skip_prefixes: tuple[str, ...] = (),
                      skip_links: tuple[str, ...] = ("arm_base_link",)) -> tuple[float, str]:
        """Minimum signed clearance (m) between all robot/camera spheres and all boxes; < 0 means collision."""
        if not self.link_spheres:
            return 1.0, ""
        boxes = self.static_boxes + list(extra_boxes)
        c, R, h, names = self._pack_boxes(boxes, self.world_padding_m, skip_prefixes)
        if not names:
            return 1.0, ""
        poses = self.kin.link_poses(q)
        pts_list, rad_list, meta = [], [], []
        for link, sps in self.link_spheres.items():
            if link in skip_links or link not in poses:
                continue
            Tl = poses[link]
            pts_list.append(Tl[:3, 3] + sps[:, :3] @ Tl[:3, :3].T)
            rad_list.append(sps[:, 3])
            meta.extend((link, idx) for idx in range(len(sps)))
        if not pts_list:
            return 1.0, ""
        centres = np.vstack(pts_list)
        radii = np.concatenate(rad_list)
        gap = sphere_box_clearance(centres[None, :, :], radii, c, R, h)[0]
        si, bi = np.unravel_index(int(np.argmin(gap)), gap.shape)
        return float(gap[si, bi]), "%s[%d] vs %s" % (meta[si][0], meta[si][1], names[bi])

    def utensil_clearance(self, q, spheres: np.ndarray, extra_boxes: list[Box] = (),
                          skip_prefixes: tuple[str, ...] = (), pad: float = 0.0) -> tuple[float, str]:
        """Minimum signed clearance (m) between tool-frame utensil spheres and boxes."""
        if spheres is None or len(spheres) == 0:
            return 1.0, ""
        boxes = self.static_boxes + list(extra_boxes)
        c, R, h, names = self._pack_boxes(boxes, pad, skip_prefixes)
        if not names:
            return 1.0, ""
        T, Rt = self.kin.fk(q)
        centres = T + spheres[:, :3] @ Rt.T
        gap = sphere_box_clearance(centres[None, :, :], spheres[:, 3], c, R, h)[0]
        si, bi = np.unravel_index(int(np.argmin(gap)), gap.shape)
        return float(gap[si, bi]), "utensil[%d] vs %s" % (si, names[bi])


def task_boxes(spec: SiteSpec, include_bowl: bool = True, include_stand: bool = True,
               include_table: bool = True) -> list[Box]:
    """Task-world obstacles in arm_mount (table, hollow 12-wall bowl/cup, top holder stand)."""
    obs: list[Box] = []
    if include_table:
        tx = [max(spec.table_x[0], 0.15), spec.table_x[1]]
        ty = list(spec.table_y)
        obs.append(Box("table", np.array([sum(tx) / 2, sum(ty) / 2, spec.table_z - 0.025]),
                       np.array([tx[1] - tx[0], ty[1] - ty[0], 0.05])))
    if include_bowl:
        bx, by = spec.bowl_xy
        tz, top, r, f = spec.table_z, spec.table_z + spec.bowl_height, spec.bowl_radius, spec.bowl_floor_above_table
        obs.append(Box("bowl_floor", np.array([bx, by, tz + f / 2]), np.array([2 * r, 2 * r, f])))
        for k in range(12):
            a = 2 * math.pi * k / 12
            obs.append(Box("bowl_wall_%d" % k,
                           np.array([bx + r * math.cos(a), by + r * math.sin(a), (tz + top) / 2]),
                           np.array([0.006, 2 * r * math.tan(math.pi / 12) + 0.004, top - tz]),
                           np.array([0.0, 0.0, math.degrees(a)])))
    if include_stand:
        hx, hy, hz = spec.holder_at
        across, along, down = spec.holder_block_m
        obs.append(Box("fork_stand", np.array([hx, hy, hz - down / 2]),
                       np.array([along, across, down]), np.array([0.0, 0.0, spec.holder_yaw_deg])))
    return obs


def margin_deg(kin: Chain, q) -> float:
    return min(min(-lo, hi) - abs(float(q[i])) for i, (lo, hi) in kin.limits.items())


def steered(kin: Chain, prev) -> list[float]:
    g = list(prev)
    for i, (lo, hi) in kin.limits.items():
        lim = min(-lo, hi)
        if abs(prev[i]) > lim - 25.0:
            g[i] = prev[i] - math.copysign(min(3.0, abs(prev[i])), prev[i])
    return g


def homotopy(kin: Chain, q0, at, n: int, max_jump_deg: float = 12.0) -> tuple[list[list[float]] | None, str | None]:
    prev, path = list(q0), [list(q0)]
    for k in range(1, n + 1):
        s = k / n
        T, R = at(s)
        q = kin.ik(T, R, steered(kin, prev))
        if q is None or margin_deg(kin, q) < 0.0:
            return None, "IK fails at %d%%" % int(100 * s)
        if max_step(q, prev) > max_jump_deg:
            return None, "jump %.1f deg at %d%%" % (max_step(q, prev), int(100 * s))
        prev = q
        path.append(q)
    return path, None


def _seed_bank(user_side: str) -> list[list[float]]:
    """Diverse 7-DoF seeds covering left/right and elbow-up/down branches for flat & 30-deg mounts."""
    s = -1.0 if user_side.strip().lower() in ("-y", "right", "right_of_arm") else 1.0
    return [
        [0.0, 30.0, 180.0, -110.0, 0.0, -45.0, 90.0],
        [0.0, 45.0, 180.0, -90.0, 0.0, -60.0, 90.0],
        [s * 25.0, 35.0, 180.0, -100.0, 0.0, -50.0, 90.0],
        [s * 60.0, 30.0, 180.0, -110.0, 0.0, -55.0, 90.0],
        [s * 95.0, 20.0, 180.0, -105.0, 0.0, -55.0, 90.0],
        [s * 120.0, 25.0, 180.0, -100.0, 0.0, -45.0, 0.0],
        [s * 145.0, 15.0, 180.0, -100.0, s * 20.0, -60.0, -90.0],
        [-s * 30.0, 35.0, 180.0, -95.0, 0.0, -55.0, 90.0],
        [0.0, 20.0, 0.0, 100.0, 0.0, 55.0, 90.0],
        [s * 50.0, 25.0, 0.0, 95.0, 0.0, 50.0, 90.0],
        [s * 100.0, 30.0, 0.0, 105.0, 0.0, 50.0, 0.0],
        [s * 150.0, 20.0, 0.0, 110.0, 0.0, 45.0, -90.0],
        [s * 175.0, -20.0, 0.0, -115.0, 0.0, -55.0, 90.0],
        [s * 170.0, -35.0, 180.0, 100.0, 0.0, 55.0, 90.0],
        [0.0, -25.0, 180.0, 110.0, 0.0, 55.0, 90.0],
        # High-reach / elbow-up seeds proven on flatbot 30-deg mount
        [-10.0, -15.0, 180.0, -105.0, 0.0, -90.0, 90.0],
        [15.0, -30.0, 0.0, 95.0, 0.0, 80.0, -90.0],
        [s * 40.0, -25.0, 180.0, 115.0, 0.0, 75.0, 90.0],
        [-s * 90.0, 40.0, -160.0, 95.0, 40.0, 80.0, -90.0],
        [s * 80.0, -35.0, 160.0, -95.0, -30.0, -75.0, 90.0],
    ]


def _down_R(yaw_deg: float, tilt_y_deg: float = 0.0) -> np.ndarray:
    """Tool orientation pointing down (tool +z = base -z), pitched by tilt_y_deg about base +y (matching flatbot's
    +30 deg forward lean so J6 stays well clear of its limit) and rotated by yaw_deg about tool z."""
    return rot("y", -tilt_y_deg) @ rot("z", yaw_deg) @ np.diag([1.0, -1.0, -1.0])


def _level_R(forward_xy: np.ndarray, cam_up: bool = True) -> np.ndarray:
    """Tool orientation with tool +z horizontal along forward_xy and wrist camera (+y_tool) pointing up."""
    z = np.array([float(forward_xy[0]), float(forward_xy[1]), 0.0])
    z /= np.linalg.norm(z)
    y = np.array([0.0, 0.0, 1.0 if cam_up else -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def solve_best_ik(kin: Chain, collider: WorldCollider, T: np.ndarray, R: np.ndarray, seeds: list[list[float]],
                  extra_boxes: list[Box], utensil_spheres: np.ndarray | None,
                  min_margin: float, min_j6: float,
                  skip_arm: tuple[str, ...] = (), skip_utensil: tuple[str, ...] = (),
                  min_arm_clear: float = 0.005, min_utensil_clear: float = 0.005,
                  prefer_q: list[float] | None = None,
                  stop_margin: float = 30.0) -> tuple[list[float] | None, dict]:
    """Multi-seed IK returning the highest-margin collision-free solution."""
    if float(np.linalg.norm(T)) > 0.92:
        return None, {}
    best_q, best_score, best_info = None, -1e9, {}
    for seed in seeds:
        q = kin.ik(T, R, seed, iters=35)
        if q is None:
            continue
        m = margin_deg(kin, q)
        if m < min_margin or abs(q[5]) < min_j6:
            continue
        ac, a_pair = collider.arm_clearance(q, extra_boxes, skip_prefixes=skip_arm)
        if ac < min_arm_clear:
            continue
        uc, u_pair = (collider.utensil_clearance(q, utensil_spheres, extra_boxes, skip_prefixes=skip_utensil)
                      if utensil_spheres is not None else (1.0, ""))
        if uc < min_utensil_clear:
            continue
        score = m + 40.0 * min(ac, 0.08) + 20.0 * min(uc, 0.08)
        if prefer_q is not None:
            score -= 0.05 * max_step(q, prefer_q)
        if score > best_score:
            best_q, best_score = q, score
            best_info = dict(margin_deg=round(m, 2), j6_deg=round(q[5], 2),
                             arm_clear_mm=round(1000 * ac, 1), arm_nearest=a_pair,
                             utensil_clear_mm=round(1000 * uc, 1), utensil_nearest=u_pair)
            if prefer_q is None and m >= stop_margin and ac >= 0.008:
                break
    return best_q, best_info


def certify_home(kin: Chain, collider: WorldCollider, spec: SiteSpec, fork_level: bool = True) -> dict:
    """Synthesize and certify a safe home pose clear of MEBot, table, and joint limits."""
    boxes = task_boxes(spec, include_bowl=True, include_stand=True, include_table=True)
    spheres = spec.utensil_spheres()
    seeds = _seed_bank(spec.user_side)
    best, best_score = None, -1e9
    if fork_level:
        candidates = [
            (np.array([x, y, z]), _level_R(np.array([1.0, 0.0, 0.0])))
            for x in (0.45, 0.55, 0.35)
            for y in (0.08, 0.0, -0.06)
            for z in (spec.table_z + 0.22, spec.table_z + 0.30)
        ]
    else:
        candidates = [
            (np.array([x, y, z]), _down_R(yaw))
            for x in (0.32, 0.40)
            for y in (0.0, 0.08 * spec.y_sign)
            for z in (spec.table_z + 0.48, spec.table_z + 0.42)
            for yaw in (0.0, 90.0 * spec.y_sign)
        ]
    for T, R in candidates:
        tip = T + R @ spec.tip_in_tool
        if tip[2] < spec.table_z + spec.min_tip_above_table + 0.02:
            continue
        q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, spheres,
                                spec.min_margin_deg, spec.min_j6_abs_deg,
                                min_arm_clear=0.002, min_utensil_clear=0.010)
        if q is None:
            continue
        score = info["margin_deg"] + 0.3 * min(info["arm_clear_mm"], 40.0)
        if score > best_score:
            best_score = score
            best = dict(ok=True, joints_deg=[round(v, 3) for v in q], tip_z=round(float(tip[2]), 4), **info)
        if best is not None and best["margin_deg"] >= 25.0:
            break
    return best or dict(ok=False, reason="no collision-free home pose with margin >= %.1f deg" % spec.min_margin_deg)


def _check_bite_chain(kin: Chain, collider: WorldCollider, spec: SiteSpec, q_overlook: list[float],
                      boxes: list[Box], offsets: list[tuple[float, float]]) -> dict:
    """Verify overlook -> over -> plunge -> scoop -> lift across a grid of food positions inside the cup."""
    T_ov, R_ov = kin.fk(q_overlook)
    tip_tool = spec.tip_in_tool
    sp_empty = spec.utensil_spheres(food=False)
    sp_food = spec.utensil_spheres(food=True)
    bowl_boxes = [b for b in boxes if b.name.startswith("bowl_")]
    o_piv = tip_tool - np.array([0.0, 0.0, max(0.0, spec.food_height_m / 2.0 - spec.punch_floor_margin_m)])
    tip_floor_bowl = spec.table_z + spec.bowl_height + spec.min_tip_above_bowl + 0.010
    worst_margin = 999.0
    worst_lift_margin = 999.0
    worst_rim_clear = 999.0
    worst_arm_clear = 999.0

    for dx, dy in offsets:
        fx, fy = spec.bowl_xy[0] + dx, spec.bowl_xy[1] + dy
        tip_ov = T_ov + R_ov @ tip_tool
        # 1. OVER: level slide so tip vertical line passes through (fx, fy)
        T_over = T_ov + np.array([fx - tip_ov[0], fy - tip_ov[1], 0.0])
        n_over = max(4, int(math.ceil(math.hypot(fx - tip_ov[0], fy - tip_ov[1]) / 0.008)))
        p_over, why = homotopy(kin, q_overlook, lambda s: (T_ov + (T_over - T_ov) * s, R_ov), n_over)
        if p_over is None:
            return dict(ok=False, reason="OVER at (%.3f, %.3f): %s" % (dx, dy, why))
        # 2. PLUNGE: straight down to bowl floor + punch_floor_margin
        tip_over = T_over + R_ov @ tip_tool
        lowest = spec.table_z + spec.bowl_floor_above_table + spec.punch_floor_margin_m
        down = float(tip_over[2] - lowest)
        if down <= 0.01:
            return dict(ok=False, reason="overlook too low over cup (down=%.3f m)" % down)
        n_pl = max(6, int(math.ceil(down / 0.010)))
        p_pl, why = homotopy(kin, p_over[-1], lambda s: (T_over - np.array([0.0, 0.0, down * s]), R_ov), n_pl)
        if p_pl is None:
            return dict(ok=False, reason="PLUNGE at (%.3f, %.3f): %s" % (dx, dy, why))
        # 3. SCOOP: late turn about base +x around food pivot to lift_m above tip_floor
        T_pl = T_over - np.array([0.0, 0.0, down])
        piv0 = T_pl + R_ov @ o_piv
        pivE = np.array([spec.bowl_xy[0], spec.bowl_xy[1], tip_floor_bowl + spec.scoop_lift_m])
        back = pivE - piv0
        rise_z = back[2]
        back[2] = 0.0

        def scoop_at(s):
            x = min(1.0, max(0.0, (s - 0.2) / 0.8))
            piv = piv0 + np.array([0.0, 0.0, rise_z * s]) + x * x * (3.0 - 2.0 * x) * back
            R = rot("x", spec.scoop_turn_deg * (s ** spec.scoop_rot_exp)) @ R_ov
            return piv - R @ o_piv, R

        p_sc, why = homotopy(kin, p_pl[-1], scoop_at, 30)
        if p_sc is None:
            return dict(ok=False, reason="SCOOP at (%.3f, %.3f): %s" % (dx, dy, why))
        # Check cup-rim clearance during scoop (specifically when shaft exits cup)
        T_sc_end, R_sc_end = kin.fk(p_sc[-1])
        # 4. LIFT: straight up to overlook tool height (where swing starts)
        lift_dz = max(0.0, float(T_ov[2] - T_sc_end[2]))
        if lift_dz > 0.002:
            n_lf = max(4, int(math.ceil(lift_dz / 0.010)))
            p_lf, why = homotopy(kin, p_sc[-1], lambda s: (T_sc_end + np.array([0.0, 0.0, lift_dz * s]), R_sc_end), n_lf)
            if p_lf is None:
                return dict(ok=False, reason="LIFT at (%.3f, %.3f): %s" % (dx, dy, why))
        else:
            p_lf = [p_sc[-1]]

        # Margin and collision checks along the chain
        for q in (p_over + p_pl + p_sc + p_lf)[::2]:
            worst_margin = min(worst_margin, margin_deg(kin, q))
            ac, a_pair = collider.arm_clearance(q, boxes, skip_prefixes=("bowl_",))
            worst_arm_clear = min(worst_arm_clear, ac)
            if ac < 0.0:
                return dict(ok=False, reason="arm collision during bite (%s: %.1f mm)" % (a_pair, 1000 * ac))
        # Check fork-shaft clearance against cup walls on the final third of scoop & lift
        for q in p_sc[len(p_sc) // 2:] + [p_lf[-1]]:
            # Check tip height above rim at scoop end
            tip_q = kin.fk(q)[0] + kin.fk(q)[1] @ tip_tool
            if q is p_sc[-1] or q is p_lf[-1]:
                worst_rim_clear = min(worst_rim_clear, float(tip_q[2] - (spec.table_z + spec.bowl_height)))
            if bowl_boxes:
                # Check upper utensil shaft spheres (above tines) against table
                uc, u_pair = collider.utensil_clearance(q, sp_food, [b for b in boxes if b.name == "table"])
                if uc < 0.0:
                    return dict(ok=False, reason="utensil hits table during scoop/lift (%s: %.1f mm)" % (u_pair, 1000 * uc))
        # Check empty fork clearance against non-bowl obstacles at OVER
        uc_ov, u_pair = collider.utensil_clearance(p_over[-1], sp_empty, boxes, skip_prefixes=("bowl_",))
        if uc_ov < 0.0:
            return dict(ok=False, reason="utensil collision at OVER (%s: %.1f mm)" % (u_pair, 1000 * uc_ov))
        m_lift = margin_deg(kin, p_lf[-1])
        worst_lift_margin = min(worst_lift_margin, m_lift)
        if m_lift < spec.min_lift_margin_deg:
            return dict(ok=False, reason="lift end margin %.1f deg < %.1f (cuRobo will refuse swing)"
                        % (m_lift, spec.min_lift_margin_deg))

    return dict(
        ok=True,
        worst_chain_margin_deg=round(worst_margin, 2),
        worst_lift_margin_deg=round(worst_lift_margin, 2),
        rim_clear_mm=round(1000 * worst_rim_clear, 1),
        worst_arm_clear_mm=round(1000 * worst_arm_clear, 1),
    )


def certify_overlook(kin: Chain, collider: WorldCollider, spec: SiteSpec,
                     heights_m: Iterable[float] | None = None,
                     tilts_deg: Iterable[float] = (0.0, 15.0, -15.0, 22.0, -22.0),
                     quick: bool = False) -> dict:
    """Find and certify an overlook pose + complete continuous bite chain (over->plunge->scoop->lift).
    Prefers vertical (tilt=0 deg) when reachable, and steps up to tilted entry (<= 22 deg, within max_tilt_deg=25)
    when a 30-deg tilted mount + long fork cannot clear a tall table/cup vertically."""
    boxes = task_boxes(spec, include_bowl=True, include_stand=False, include_table=True)
    spheres = spec.utensil_spheres()
    seeds = _seed_bank(spec.user_side)
    if quick:
        seeds = seeds[:8] + seeds[-4:]
    r = spec.bowl_radius * 0.45
    offsets = [(0.0, 0.0)] if quick else [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)]
    yaws = (0.0, 90.0 * spec.y_sign, -90.0 * spec.y_sign) if quick else (0.0, 45.0, 90.0, -45.0, -90.0, 180.0)
    cam_t, cam_a = np.asarray(spec.cam_in_tool_m, float), spec.cam_rot[:, 2]
    candidates = []
    last_err = "no IK solution"

    for tilt_y in tilts_deg:
        for yaw in yaws:
            R = _down_R(yaw, tilt_y)
            cam_b, a_b = R @ cam_t, R @ cam_a
            if -a_b[2] < 0.5:
                continue
            tip_below_cam = float(cam_b[2] - (R @ spec.tip_in_tool)[2])
            min_h = spec.bowl_height + spec.min_tip_above_bowl + tip_below_cam
            hs = ((round(min_h + 0.015, 3), round(min_h + 0.045, 3)) if quick
                  else (round(min_h + 0.015, 3), round(min_h + 0.04, 3), round(min_h + 0.07, 3))) if heights_m is None else heights_m
            for h in hs:
                off = cam_b[:2] + a_b[:2] * h / (-a_b[2])
                T = np.array([spec.bowl_xy[0] - off[0], spec.bowl_xy[1] - off[1], spec.table_z + h - cam_b[2]])
                tip = T + R @ spec.tip_in_tool
                if tip[2] < spec.table_z + spec.bowl_height + spec.min_tip_above_bowl:
                    last_err = "tip too low at tilt=%.0f h=%.2f (tip_z=%.3f)" % (tilt_y, h, tip[2])
                    continue
                q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, spheres,
                                        spec.min_margin_deg, spec.min_j6_abs_deg,
                                        skip_utensil=("bowl_",), min_arm_clear=0.001)
                if q is not None:
                    pre_score = info["margin_deg"] - 0.8 * abs(tilt_y) - 15.0 * abs(h - (min_h + 0.02))
                    candidates.append((pre_score, tilt_y, h, yaw, tip, q, info))
    candidates.sort(key=lambda c: c[0], reverse=True)
    best, best_score = None, -1e9
    for _, tilt_y, h, yaw, tip, q, info in candidates[:(3 if quick else 8)]:
        chain_res = _check_bite_chain(kin, collider, spec, q, boxes, offsets)
        if not chain_res["ok"]:
            last_err = chain_res["reason"]
            continue
        score = (info["margin_deg"] + chain_res["worst_lift_margin_deg"]
                 + 0.2 * min(chain_res["rim_clear_mm"], 80.0)
                 + 0.2 * min(chain_res["worst_arm_clear_mm"], 40.0)
                 - 0.8 * tilt_y)
        if score > best_score:
            best_score = score
            best = {
                **info,
                **chain_res,
                "ok": True,
                "joints_deg": [round(v, 3) for v in q],
                "overlook_camera_height_m": round(h, 3),
                "tilt_deg": tilt_y,
                "yaw_deg": yaw,
                "tip_z": round(float(tip[2]), 4),
            }
        if quick:
            break
    return best or dict(ok=False, reason=last_err)


def certify_deliver(kin: Chain, collider: WorldCollider, spec: SiteSpec) -> dict:
    """Find and certify a head-on delivery look in front of the mouth + 3D perturbation approach/retract."""
    boxes = task_boxes(spec, include_bowl=True, include_stand=True, include_table=True)
    spheres = spec.utensil_spheres(food=True)
    seeds = _seed_bank(spec.user_side)
    mouth = np.asarray(spec.mouth, float)
    tip_tool = spec.tip_in_tool
    candidates = []
    last_err = "no collision-free deliver look"

    for dist_m in (0.18, 0.22, 0.14, 0.26, 0.30):
        for dy in (0.0, 0.05 * (-spec.y_sign), 0.10 * (-spec.y_sign), 0.05 * spec.y_sign):
            for dz in (0.0, 0.02, -0.02, 0.05):
                look_tip = mouth + np.array([dist_m, dy, dz])
                fwd = mouth - look_tip
                fwd[2] = 0.0
                if np.linalg.norm(fwd) < 0.05:
                    continue
                R = _level_R(fwd, cam_up=True)
                T = look_tip - R @ tip_tool
                q, info = solve_best_ik(kin, collider, T, R, seeds, boxes, spheres,
                                        spec.min_margin_deg, spec.min_j6_abs_deg,
                                        min_arm_clear=0.002, min_utensil_clear=0.005)
                if q is not None:
                    pre_score = info["margin_deg"] + 0.3 * min(info["arm_clear_mm"], 40.0) - 20.0 * abs(dy)
                    candidates.append((pre_score, dist_m, dy, look_tip, T, R, q, info))

    candidates.sort(key=lambda c: c[0], reverse=True)
    perturb = [(0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (-0.04, 0.0, 0.0),
               (0.0, 0.04, 0.0), (0.0, -0.04, 0.0), (0.0, 0.0, 0.04), (0.0, 0.0, -0.04)]
    for _, dist_m, _, look_tip, T, R, q, info in candidates[:8]:
        ax = axis(R)
        worst_app_margin = 999.0
        ok_all = True
        for pdx, pdy, pdz in perturb:
            m_pt = mouth + np.array([pdx, pdy, pdz])
            dh = m_pt[:2] - look_tip[:2]
            yaw = math.degrees(math.atan2(ax[0] * dh[1] - ax[1] * dh[0], ax[0] * dh[0] + ax[1] * dh[1]))
            yaw = float(np.clip(yaw, -15.0, 15.0))
            Rg = rot("z", yaw) @ R
            goal_tip = m_pt - spec.delivery_stop_m * axis(Rg)
            Tg = goal_tip - Rg @ tip_tool
            L = float(np.linalg.norm(Tg - T))
            n = max(12, int(math.ceil(L / 0.010)))
            p_app, why = homotopy(kin, q, lambda s: (T + (Tg - T) * s, rot("z", yaw * s) @ R), n)
            if p_app is None:
                ok_all, last_err = False, "approach failed at mouth+%s: %s" % ((pdx, pdy, pdz), why)
                break
            for qa in p_app[::3]:
                worst_app_margin = min(worst_app_margin, margin_deg(kin, qa))
                ac, a_pair = collider.arm_clearance(qa, boxes, skip_prefixes=("person/",))
                if ac < 0.0:
                    ok_all, last_err = False, "approach arm collision (%s)" % a_pair
                    break
            if not ok_all:
                break
        if ok_all:
            return dict(ok=True, joints_deg=[round(v, 3) for v in q],
                        look_dist_m=dist_m, look_tip=[round(float(v), 4) for v in look_tip],
                        worst_approach_margin_deg=round(worst_app_margin, 2), **info)
    return dict(ok=False, reason=last_err)


def certify_fork_holder(kin: Chain, collider: WorldCollider, spec: SiteSpec, quick: bool = False) -> dict:
    """Certify fork_look and the complete top-holder pick/put-back chain (hover -> in -> lift), plus max lift."""
    boxes = task_boxes(spec, include_bowl=True, include_stand=False, include_table=True)
    seeds = _seed_bank(spec.user_side)
    if quick:
        seeds = seeds[:8] + seeds[-4:]
    hx, hy, hz = spec.holder_at
    ft = spec.fingertips_in_tool
    cam_t, cam_a = np.asarray(spec.cam_in_tool_m, float), spec.cam_rot[:, 2]
    yaws = (spec.holder_yaw_deg, spec.holder_yaw_deg + 180.0)
    best_chain, best_score, last_err = None, -1e9, "no reachable hover over holder"

    for yaw in yaws:
        R = _down_R(yaw)
        T_hover = np.array([hx, hy, hz + spec.holder_above_m]) - R @ ft
        q_hov, info_h = solve_best_ik(kin, collider, T_hover, R, seeds, boxes, None,
                                      4.0, spec.min_j6_abs_deg, min_arm_clear=0.001)
        if q_hov is None:
            last_err = "hover over (%.3f, %.3f, %.3f) unreachable or collides" % (hx, hy, hz)
            continue
        dz_in = spec.holder_above_m + spec.holder_insert_m
        p_in, why = homotopy(kin, q_hov, lambda s: (T_hover - np.array([0.0, 0.0, dz_in * s]), R),
                             max(6, int(math.ceil(dz_in / 0.005))))
        if p_in is None:
            last_err = "insert failed: %s" % why
            continue
        T_in = T_hover - np.array([0.0, 0.0, dz_in])
        p_lift, why = homotopy(kin, p_in[-1], lambda s: (T_in + np.array([0.0, 0.0, spec.holder_lift_m * s]), R),
                               max(8, int(math.ceil(spec.holder_lift_m / 0.005))))
        if p_lift is None:
            last_err = "lift %.0f mm failed: %s" % (1000 * spec.holder_lift_m, why)
            continue
        max_lift = spec.holder_lift_m
        if not quick:
            for probe in np.linspace(spec.holder_lift_m + 0.01, 0.16, 10):
                pp, _ = homotopy(kin, p_in[-1], lambda s: (T_in + np.array([0.0, 0.0, float(probe) * s]), R),
                                 max(8, int(math.ceil(float(probe) / 0.006))))
                if pp is None:
                    break
                max_lift = float(probe)
        cam_b, a_b = R @ cam_t, R @ cam_a
        q_look, info_l, look_h = None, {}, None
        for lh in (0.20, 0.18, 0.24, 0.15, 0.28):
            off = cam_b[:2] + a_b[:2] * lh / (-a_b[2])
            T_look = np.array([hx - off[0], hy - off[1], hz + lh - cam_b[2]])
            ql, il = solve_best_ik(kin, collider, T_look, R, [q_hov] + seeds, boxes, None,
                                   spec.min_margin_deg, spec.min_j6_abs_deg, min_arm_clear=0.001, prefer_q=q_hov)
            if ql is not None:
                q_look, info_l, look_h = ql, il, lh
                break
        if q_look is None:
            last_err = "fork_look unreachable with margin >= %.1f deg" % spec.min_margin_deg
            continue
        m_lift_end = margin_deg(kin, p_lift[-1])
        score = info_l["margin_deg"] + m_lift_end + 100.0 * max_lift
        if score > best_score:
            best_score = score
            best_chain = dict(
                ok=True,
                joints_deg=[round(v, 3) for v in q_look],
                hover_joints_deg=[round(v, 3) for v in q_hov],
                lift_end_joints_deg=[round(v, 3) for v in p_lift[-1]],
                look_above_rim_m=look_h,
                yaw_deg=yaw,
                hover_margin_deg=info_h["margin_deg"],
                lift_end_margin_deg=round(m_lift_end, 2),
                max_reachable_lift_m=round(max_lift, 3),
                **info_l,
            )
    return best_chain or dict(ok=False, reason=last_err)


def sweep_bowl_envelope(kin: Chain, collider: WorldCollider, spec: SiteSpec,
                        xs: Iterable[float] = (0.36, 0.42, 0.48, 0.54, 0.60, 0.66),
                        ys: Iterable[float] = (-0.32, -0.24, -0.16, -0.08, 0.00, 0.08, 0.16)) -> dict:
    """Sweep bowl (x, y) over the table and return the exact feasible placement envelope."""
    xs, ys = list(xs), list(ys)
    grid = {}
    lines = ["Bowl placement map (z=%.3f m, fork=%.3f m)  [OK=lift_margin_deg, .=fail]:" % (spec.table_z, spec.glass_to_tip_m)]
    lines.append("  y\\x  " + " ".join("%6.2f" % x for x in xs))
    for y in ys:
        row = []
        for x in xs:
            s = SiteSpec(**{**spec.__dict__, "bowl_xy": (x, y)})
            res = certify_overlook(kin, collider, s, quick=True)
            grid["%.2f,%.2f" % (x, y)] = res
            row.append("%5.1f°" % res["worst_lift_margin_deg"] if res["ok"] else "   .  ")
        lines.append("%6.2f " % y + " ".join(row))
    return dict(ascii="\n".join(lines), cells=grid)


def sweep_holder_envelope(kin: Chain, collider: WorldCollider, spec: SiteSpec,
                          xs: Iterable[float] = (0.38, 0.44, 0.50, 0.56, 0.62),
                          ys: Iterable[float] = (-0.32, -0.24, -0.16, -0.08, 0.00, 0.08, 0.16)) -> dict:
    """Sweep top-holder (x, y) at spec.holder_at[2] and return the exact feasible placement envelope."""
    xs, ys = list(xs), list(ys)
    grid = {}
    lines = ["Top-holder placement map (rim_z=%.3f m, lift=%.0f mm)  [OK=look_margin_deg, .=fail]:"
             % (spec.holder_at[2], 1000 * spec.holder_lift_m)]
    lines.append("  y\\x  " + " ".join("%6.2f" % x for x in xs))
    for y in ys:
        row = []
        for x in xs:
            s = SiteSpec(**{**spec.__dict__, "holder_at": (x, y, spec.holder_at[2])})
            res = certify_fork_holder(kin, collider, s, quick=True)
            grid["%.2f,%.2f" % (x, y)] = res
            row.append("%5.1f°" % res["margin_deg"] if res["ok"] else "   .  ")
        lines.append("%6.2f " % y + " ".join(row))
    return dict(ascii="\n".join(lines), cells=grid)


def certify_site(urdf: Path, spec: SiteSpec, curobo_dir: Path | None = None, sweep: bool = False) -> dict:
    """Run full certification for home, overlook+bite, deliver+approach, and fork_look+pick."""
    kin = Chain(urdf)
    collider = WorldCollider.from_curobo_dir(kin, curobo_dir, world_padding_m=spec.world_padding_m)
    report = dict(
        site=spec.name,
        urdf=str(urdf),
        base_frame=kin.base,
        tool_from_flange_m=[round(float(v), 4) for v in kin.tool_from_flange_m],
        curobo_layers=len(collider.static_boxes),
        robot_collision_links=len(collider.link_spheres),
        home=certify_home(kin, collider, spec, fork_level=(spec.user_side == "-y")),
        overlook=certify_overlook(kin, collider, spec),
        deliver=certify_deliver(kin, collider, spec),
        fork_look=certify_fork_holder(kin, collider, spec),
    )
    if sweep:
        report["bowl_sweep"] = sweep_bowl_envelope(kin, collider, spec)
        report["holder_sweep"] = sweep_holder_envelope(kin, collider, spec)
    report["all_ok"] = all(report[k]["ok"] for k in ("home", "overlook", "deliver", "fork_look"))
    return report


def write_poses(report: dict, out_dir: Path) -> None:
    """Write certified pose JSONs in rammp_feeding's exact state_dir format."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for name in ("home", "overlook", "deliver", "fork_look"):
        entry = report[name]
        if entry.get("ok"):
            (out_dir / ("%s.json" % name)).write_text(json.dumps(dict(
                name=name,
                joints_deg=entry["joints_deg"],
                certified=True,
                site=report["site"],
                tool_from_flange_m=report["tool_from_flange_m"],
                t=now,
            ), indent=1) + "\n")


def _print_report(rep: dict) -> None:
    print("=== RAMMP Pose & Task-Chain Certification (%s) ===" % rep["site"])
    print("URDF: %s  base=%s  tool_from_flange_m=%s  curobo_links=%d  static_boxes=%d"
          % (rep["urdf"], rep["base_frame"], rep["tool_from_flange_m"],
             rep["robot_collision_links"], rep["curobo_layers"]))
    for name in ("home", "overlook", "deliver", "fork_look"):
        r = rep[name]
        if r["ok"]:
            extra = {k: v for k, v in r.items() if k not in ("ok", "joints_deg", "hover_joints_deg", "lift_end_joints_deg")}
            print("  [PASS] %-10s q=%s  %s" % (name, r["joints_deg"], extra))
        else:
            print("  [FAIL] %-10s %s" % (name, r.get("reason")))
    if "bowl_sweep" in rep:
        print("\n" + rep["bowl_sweep"]["ascii"])
    if "holder_sweep" in rep:
        print("\n" + rep["holder_sweep"]["ascii"])
    print("RESULT: %s" % ("ALL CERTIFIED" if rep["all_ok"] else "INCOMPLETE"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Certify safe poses & full task chains for flatbot or dojo.")
    ap.add_argument("--urdf", type=Path, required=True, help="Robot URDF (e.g. tests/arm_flatbot.urdf)")
    ap.add_argument("--curobo-dir", type=Path, default=None, help="Robot cuRobo config dir (robot.yaml + layer_*.yaml)")
    ap.add_argument("--site", default="flatbot", choices=("flatbot", "dojo"), help="Preset site geometry")
    ap.add_argument("--table-z", type=float, default=None)
    ap.add_argument("--bowl-xy", type=float, nargs=2, default=None)
    ap.add_argument("--holder-at", type=float, nargs=3, default=None)
    ap.add_argument("--mouth", type=float, nargs=3, default=None)
    ap.add_argument("--glass-to-tip", type=float, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="Write certified home/overlook/deliver/fork_look.json here")
    ap.add_argument("--report-json", type=Path, default=None, help="Write full JSON certification report here")
    ap.add_argument("--sweep", action="store_true", help="Sweep bowl placement envelope over the table")
    args = ap.parse_args(argv)

    if args.site == "dojo":
        spec = SiteSpec(
            name="dojo", user_side="+y", table_z=0.0072, table_x=(0.08, 0.76), table_y=(-0.30, 0.80),
            bowl_xy=(0.290, 0.158), bowl_radius=0.07, bowl_height=0.06,
            cam_in_tool_m=(0.0, 0.075, -0.125), cam_quat_xyzw=(0.0, 0.0, 1.0, 0.0),
            glass_to_tip_m=0.233, glass_to_fingertips_m=0.162, scoop_rot_exp=0.8,
            holder_at=(0.42, 0.02, 0.2072), holder_yaw_deg=64.0,
            mouth=(-0.277, 0.306, 0.428),
        )
    else:
        spec = SiteSpec()
    if args.table_z is not None:
        spec.table_z = args.table_z
    if args.bowl_xy is not None:
        spec.bowl_xy = tuple(args.bowl_xy)
    if args.holder_at is not None:
        spec.holder_at = tuple(args.holder_at)
    if args.mouth is not None:
        spec.mouth = tuple(args.mouth)
    if args.glass_to_tip is not None:
        spec.glass_to_tip_m = args.glass_to_tip

    rep = certify_site(args.urdf, spec, args.curobo_dir, sweep=args.sweep)
    _print_report(rep)
    if args.out_dir is not None:
        write_poses(rep, args.out_dir)
        print("Wrote certified pose JSONs to %s" % args.out_dir)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2) + "\n")
    return 0 if rep["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
