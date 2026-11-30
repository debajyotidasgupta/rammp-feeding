"""Record a clean, overlay-free 1280x720 MuJoCo drinking demo video:
  Left (720x720):        3D MuJoCo flatbot simulation (no overlays)
  Top-right (560x360):   raw OAK-D Pro wrist-camera RGB (no overlays)
  Bottom-right (560x360): raw OAK-D Pro colorized metric depth (no overlays)

Exact cycle recorded:
  home -> hover (drink_gaze) -> detect handle hole -> move to pickup -> open gripper (lock grooves) ->
  pickup (lift) -> rotate to face user (drink_hold -> drink_deliver) -> open-mouth detection (MediaPipe) ->
  move toward user (10 cm stop) -> wait 5 s to drink -> come back -> rotate back -> set cup down ->
  close grippers -> back off -> return home.

Usage:
  .venv/bin/python sim/record_full_demo.py --out out/sim/flatbot_drink_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DRINK_ROOT = ROOT.parent / "rammp-drinking"
for p in (str(ROOT), str(DRINK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rammp_drinking.certify import DrinkSpec, _drink_seeds  # noqa: E402
from rammp_feeding.certify import SiteSpec, _down_R, _level_R  # noqa: E402
from rammp_feeding.geometry import rot, rpy_matrix  # noqa: E402
from rammp_feeding.kinematics import Chain  # noqa: E402
from sim.flatbot_live import _best_ik, _interp_joints, _level_arc_ik, _line_ik, _set_mouth_open  # noqa: E402
from sim.flatbot_rollout import build_dynamic_mjcf  # noqa: E402
from sim.flatbot_wrist_window import (  # noqa: E402
    detect_face_from_xml,
    perceive_sam3_from_xml,
    perceive_target_from_xml,
    sam3_available,
)


def _compose_clean_frame(ext_rgb: np.ndarray, wr_rgb: np.ndarray, wr_dep: np.ndarray) -> np.ndarray:
    """Clean 1280x720 BGR frame with zero overlays: 720x720 3D sim left | 560x360 RGB top-right | 560x360 depth bottom-right."""
    left = cv2.cvtColor(ext_rgb, cv2.COLOR_RGB2BGR)
    if left.shape[:2] != (720, 720):
        left = cv2.resize(left, (720, 720), interpolation=cv2.INTER_AREA)

    rgb_bgr = cv2.cvtColor(wr_rgb, cv2.COLOR_RGB2BGR)
    if rgb_bgr.shape[:2] != (360, 560):
        rgb_bgr = cv2.resize(rgb_bgr, (560, 360), interpolation=cv2.INTER_AREA)

    d_clip = np.clip((wr_dep - 0.15) / (1.20 - 0.15), 0.0, 1.0)
    d_bgr = cv2.applyColorMap((255.0 * (1.0 - d_clip)).astype(np.uint8), cv2.COLORMAP_TURBO)
    d_bgr[~np.isfinite(wr_dep) | (wr_dep > 1.8)] = (20, 22, 28)
    if d_bgr.shape[:2] != (360, 560):
        d_bgr = cv2.resize(d_bgr, (560, 360), interpolation=cv2.INTER_AREA)

    return np.hstack([left, np.vstack([rgb_bgr, d_bgr])])


def _record_segments(
    writer: cv2.VideoWriter,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    r_ext: mujoco.Renderer,
    r_rgb: mujoco.Renderer,
    r_dep: mujoco.Renderer,
    wr_opt: mujoco.MjvOption,
    cam_ext: mujoco.MjvCamera,
    prev_cmd_rad: np.ndarray,
    segments: list[tuple[str, np.ndarray, float | tuple[float, float], float, bool]],
    fps: int,
    tag: str = "demo",
) -> np.ndarray:
    dt = m.opt.timestep
    steps_per_frame = max(1, int(round((1.0 / fps) / dt)))
    for phase, traj_deg, grip_ctrl, dur_s, mouth_open in segments:
        print(f"  [{tag}] {phase}", flush=True)
        traj_rad = np.unwrap(np.radians(traj_deg), axis=0)
        traj_rad = traj_rad + (
            np.arctan2(np.sin(traj_rad[0] - prev_cmd_rad), np.cos(traj_rad[0] - prev_cmd_rad))
            - (traj_rad[0] - prev_cmd_rad)
        )
        n_sim = max(steps_per_frame, int(round(dur_s / dt)))
        for s in range(n_sim):
            u = s / max(1, n_sim - 1)
            fidx = u * (len(traj_rad) - 1)
            i0 = int(fidx)
            i1 = min(len(traj_rad) - 1, i0 + 1)
            cmd = (1.0 - (fidx - i0)) * traj_rad[i0] + (fidx - i0) * traj_rad[i1]
            prev_cmd_rad = cmd
            d.ctrl[:7] = cmd
            if isinstance(grip_ctrl, (tuple, list)):
                d.ctrl[7] = float(grip_ctrl[0]) + u * (float(grip_ctrl[1]) - float(grip_ctrl[0]))
            else:
                d.ctrl[7] = float(grip_ctrl)
            _set_mouth_open(m, d, mouth_open)
            mujoco.mj_step(m, d)
            if s % steps_per_frame == 0 or s == n_sim - 1:
                r_ext.update_scene(d, camera=cam_ext, scene_option=wr_opt)
                ext_rgb = r_ext.render().copy()
                r_rgb.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
                wr_rgb = r_rgb.render().copy()
                r_dep.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
                wr_dep = r_dep.render().copy()
                writer.write(_compose_clean_frame(ext_rgb, wr_rgb, wr_dep))
    return prev_cmd_rad


def _record_feeding(out_path: Path, fps: int, sam3_url: str) -> int:
    ramms_sim = ROOT / "out/sim/ramms-sim"
    curobo_dir = ROOT.parent / "rammp-deployments/december_2026/config/robots/flatbot/curobo"
    kin = Chain((ROOT / "tests/arm_flatbot.urdf").read_text())
    poses_dir = ROOT / "tests/poses_flatbot"

    hx, hy, hz = 0.50, 0.08, 0.377
    spec = SiteSpec(bowl_xy=(0.50, -0.10), glass_to_tip_m=0.285, holder_at=(hx, hy, hz))
    xml_feed = build_dynamic_mjcf(
        "feeding_full",
        ROOT / "out/sim/flatbot_demo_feeding.xml",
        ramms_sim,
        curobo_dir,
        spec,
    )
    m = mujoco.MjModel.from_xml_path(str(xml_feed))
    d = mujoco.MjData(m)
    arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]

    q_home = np.array(json.loads((poses_dir / "home.json").read_text())["joints_deg"], float)
    q_flook = np.array(json.loads((poses_dir / "fork_look.json").read_text())["joints_deg"], float)
    q_over = np.array(json.loads((poses_dir / "overlook.json").read_text())["joints_deg"], float)
    q_del = np.array(json.loads((poses_dir / "deliver.json").read_text())["joints_deg"], float)

    fork_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dynamic_fork")
    tip_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fork_tip")
    eq_ids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_food_1"),
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_food_2"),
    ]
    food_bids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "food_cube_1"),
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "food_cube_2"),
    ]
    food_jids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "food_free_1"),
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "food_free_2"),
    ]

    q0_rad = np.radians(q_home)
    mujoco.mj_resetData(m, d)
    for eq_i in eq_ids:
        d.eq_active[eq_i] = 0
    for idx, adr in enumerate(arm_qadr):
        d.qpos[adr] = q0_rad[idx]
    d.ctrl[:7] = q0_rad
    d.ctrl[7] = 255.0
    for _ in range(150):
        _set_mouth_open(m, d, False)
        mujoco.mj_step(m, d)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for fourcc_s in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_s), float(fps), (1280, 720))
        if writer.isOpened():
            print(f"VideoWriter opened ({fourcc_s}) -> {out_path}", flush=True)
            break
    assert writer is not None and writer.isOpened(), "Failed to open VideoWriter"

    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_ext = mujoco.Renderer(m, 720, 720)
    r_rgb = mujoco.Renderer(m, 360, 560)
    r_dep = mujoco.Renderer(m, 360, 560)
    r_dep.enable_depth_rendering()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.24, -0.14, 0.36]
    cam.distance = 1.62
    cam.azimuth = 138.0
    cam.elevation = -23.0

    ft_mj = np.array([0.0, 0.0, 0.0631])
    tip_tool = spec.tip_in_tool
    R_down = _down_R(0.0, 0.0)
    G_HOLD = 135.0

    prev = _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, q0_rad,
        [
            ("1_home", np.tile(q_home, (5, 1)), 255.0, 0.6, False),
            ("2_fork_look", _interp_joints(q_home, q_flook, 25), 255.0, 1.0, False),
        ],
        fps,
    )

    if sam3_url:
        fperc = perceive_sam3_from_xml(xml_feed, d.qpos.copy(), "fork", sam3_url=sam3_url)
    else:
        fperc = perceive_target_from_xml(xml_feed, d.qpos.copy(), "fork", ("fork_block_wall_", "fork_opening_dark_vis"))
    px, py = (float(fperc["centroid"][0]), float(fperc["centroid"][1])) if fperc.get("ok") else (hx, hy)
    err_mm = 1000.0 * float(np.hypot(px - hx, py - hy))
    print(f"  [feeding] Fork opening ({fperc.get('source', 'sim')}): ({px:.3f}, {py:.3f}, {hz:.3f}) | err={err_mm:.1f}mm", flush=True)

    p_hover = np.array([px, py, hz + 0.032]) - R_down @ ft_mj
    p_in = np.array([px, py, hz - 0.0265]) - R_down @ ft_mj
    p_seat = np.array([px, py, hz - 0.0230]) - R_down @ ft_mj
    p_lift1 = p_in + np.array([0.0, 0.0, 0.055])
    q_in = kin.ik(p_in, R_down, q_flook)
    if q_in is None or q_in[3] > -15.0:
        q_in = _best_ik(kin, p_in, R_down, [q_flook, q_over])
    assert q_in is not None
    tr_in = _line_ik(kin, q_in, p_in, R_down, p_hover, R_down, steps=15)[::-1]
    q_hover = tr_in[0]
    tr_lift1 = _line_ik(kin, tr_in[-1], p_in, R_down, p_lift1, R_down, steps=16)
    p1_l, R1_l = kin.fk(tr_lift1[-1])
    tip1_z = float((p1_l + R1_l @ tip_tool)[2])
    tip_clear_z = hz + 0.025
    qc = tr_lift1[-1]
    tr_lift2 = [qc]
    for s in np.linspace(0.0, 1.0, 20)[1:]:
        Rs = _down_R(0.0, 18.0 * s)
        ts = np.array([px, py, tip1_z + s * (tip_clear_z - tip1_z)])
        qn = kin.ik(ts - Rs @ tip_tool, Rs, qc)
        assert qn is not None
        qc = np.asarray(qn, float)
        tr_lift2.append(qc)
    tr_lift_full = np.vstack([tr_lift1, np.array(tr_lift2)[1:]])
    tr_lower = _line_ik(kin, tr_lift1[-1], p_lift1, R_down, p_seat, R_down, steps=16)
    tr_up_out = _line_ik(kin, tr_lower[-1], p_seat, R_down, p_hover, R_down, steps=15)

    prev = _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
        [
            ("3_fork_hover", _interp_joints(q_flook, q_hover, 20), 255.0, 0.8, False),
            ("4_fork_insert", tr_in, 255.0, 0.9, False),
            ("5_fork_lock_open", np.tile(tr_in[-1], (15, 1)), (255.0, G_HOLD), 0.8, False),
            ("6_fork_lift_straight_up", tr_lift_full, G_HOLD, 1.6, False),
            ("7_to_food_detect (overlook)", _interp_joints(tr_lift_full[-1], q_over, 25), G_HOLD, 1.0, False),
        ],
        fps,
    )

    p_ov, R_ov = kin.fk(q_over)
    rim_z = spec.table_z + spec.bowl_height
    plunge_z = spec.table_z + spec.bowl_floor_above_table + spec.punch_floor_margin_m

    bite_num = 0
    while bite_num < 4:
        found = None
        if sam3_url:
            fp = perceive_sam3_from_xml(xml_feed, d.qpos.copy(), "feeding", sam3_url=sam3_url)
            if fp.get("ok"):
                fx, fy, fz = fp["centroid"]
                dists = [float(np.linalg.norm(d.xpos[fb][:2] - np.array([fx, fy]))) for fb in food_bids]
                idx_f = int(np.argmin(dists))
                found = (idx_f, fp)
        else:
            for idx_f, gname in enumerate(("food_geom_1", "food_geom_2")):
                fp = perceive_target_from_xml(xml_feed, d.qpos.copy(), "feeding", (gname,))
                if fp.get("ok"):
                    found = (idx_f, fp)
                    break
        if found is None:
            print("  [feeding] BOWL EMPTY (0 strawberries remaining) -> dropping off fork!", flush=True)
            prev = _record_segments(
                writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
                [("bowl_empty_pause", np.tile(q_over, (5, 1)), G_HOLD, 0.8, False)],
                fps,
            )
            break

        bite_num += 1
        idx_f, fp = found
        fx, fy, fz = fp["centroid"]
        print(f"  [feeding] BITE {bite_num} ({fp.get('source', 'sim')}): score={fp.get('score')} @ ({fx:.3f}, {fy:.3f}, {fz:.3f})", flush=True)

        p_over_tool = np.array([fx, fy, rim_z + 0.030]) - R_ov @ tip_tool
        p_plunge_tool = np.array([fx, fy, plunge_z]) - R_ov @ tip_tool
        tr_to_over = _line_ik(kin, q_over, p_ov, R_ov, p_over_tool, R_ov, steps=20)
        tr_plunge = _line_ik(kin, tr_to_over[-1], p_over_tool, R_ov, p_plunge_tool, R_ov, steps=20)
        tr_scoop_list = [tr_plunge[-1]]
        q_cur = tr_plunge[-1]
        for s in np.linspace(0.0, 1.0, 30)[1:]:
            ang_deg = float(spec.scoop_turn_deg) * (s ** spec.scoop_rot_exp)
            R_s = rot("x", ang_deg) @ R_ov
            tip_s = np.array([fx, fy, plunge_z + s * (rim_z + spec.scoop_lift_m - plunge_z)])
            qn = kin.ik(tip_s - R_s @ tip_tool, R_s, q_cur)
            assert qn is not None
            q_cur = np.asarray(qn, float)
            tr_scoop_list.append(q_cur)
        tr_scoop = np.array(tr_scoop_list)

        prev = _record_segments(
            writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
            [
                (f"bite{bite_num}_over_food", tr_to_over, G_HOLD, 0.9, False),
                (f"bite{bite_num}_pierce_food", tr_plunge, G_HOLD, 1.0, False),
            ],
            fps,
        )

        # Attach pierced strawberry cleanly onto fork tines at exact current relative pose (zero impulse)
        fb = food_bids[idx_f]
        R_fk = d.xmat[fork_bid].reshape(3, 3)
        R_fb = d.xmat[fb].reshape(3, 3)
        p_rel = R_fk.T @ (d.xpos[fb] - d.xpos[fork_bid])
        q_rel = np.zeros(4)
        mujoco.mju_mat2Quat(q_rel, (R_fk.T @ R_fb).ravel())
        m.eq_data[eq_ids[idx_f], 0:3] = 0.0
        m.eq_data[eq_ids[idx_f], 3:6] = p_rel
        m.eq_data[eq_ids[idx_f], 6:10] = q_rel
        d.eq_active[eq_ids[idx_f]] = 1

        prev = _record_segments(
            writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
            [
                (f"bite{bite_num}_scoop_turn", tr_scoop, G_HOLD, 1.6, False),
                (f"bite{bite_num}_turn_to_face", _interp_joints(tr_scoop[-1], q_del, 35), G_HOLD, 1.4, False),
            ],
            fps,
        )

        # Real MediaPipe open-mouth detection (closed -> open)
        _set_mouth_open(m, d, False)
        mujoco.mj_forward(m, d)
        fc = detect_face_from_xml(xml_feed, d.qpos.copy())
        print(f"  [feeding] BITE {bite_num} MediaPipe closed: MAR={fc.get('mar')}", flush=True)
        prev = _record_segments(
            writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
            [(f"bite{bite_num}_wait_closed_mouth", np.tile(q_del, (10, 1)), G_HOLD, 1.3, False)],
            fps,
        )

        _set_mouth_open(m, d, True)
        mujoco.mj_forward(m, d)
        fo = detect_face_from_xml(xml_feed, d.qpos.copy())
        mouth = np.array(fo["mouth_xyz"], float) if fo.get("ok") else np.array(spec.mouth)
        print(f"  [feeding] BITE {bite_num} MediaPipe open: MAR={fo.get('mar')}", flush=True)

        p_del, R_del = kin.fk(q_del)
        ax = R_del[:, 2]
        p_near = (mouth - 0.08 * ax) - R_del @ tip_tool
        tr_app = _line_ik(kin, q_del, p_del, R_del, p_near, R_del, steps=22)

        prev = _record_segments(
            writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
            [
                (f"bite{bite_num}_open_mouth_confirmed", np.tile(q_del, (8, 1)), G_HOLD, 0.7, True),
                (f"bite{bite_num}_approach_8cm", tr_app, G_HOLD, 1.3, True),
                (f"bite{bite_num}_bite_detector", np.tile(tr_app[-1], (10, 1)), G_HOLD, 1.6, True),
            ],
            fps,
        )

        tip_dist_mm = 1000.0 * float(np.linalg.norm(d.site_xpos[tip_sid] - mouth))
        print(f"  [feeding] Bite {bite_num} taken! (tip->MediaPipe mouth = {tip_dist_mm:.1f} mm)", flush=True)
        d.eq_active[eq_ids[idx_f]] = 0
        qadr_f = m.jnt_qposadr[food_jids[idx_f]]
        d.qpos[qadr_f:qadr_f + 3] = [0.0, 0.0, -5.0]
        d.qvel[m.jnt_dofadr[food_jids[idx_f]]:m.jnt_dofadr[food_jids[idx_f]] + 6] = 0.0
        mujoco.mj_forward(m, d)

        prev = _record_segments(
            writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
            [
                (f"bite{bite_num}_retract", tr_app[::-1], G_HOLD, 1.2, False),
                (f"bite{bite_num}_rotate_to_overlook", _interp_joints(q_del, q_over, 35), G_HOLD, 1.5, False),
            ],
            fps,
        )

    # Drop off fork straight down into black-box holder -> close -> settle -> rise -> home
    _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
        [
            ("drop_over_holder", _interp_joints(q_over, tr_lift_full[-1], 25), G_HOLD, 1.0, False),
            ("drop_straight_into_box", np.vstack([tr_lift2[::-1], tr_lower[1:]]), G_HOLD, 1.8, False),
            ("drop_close_release", np.tile(tr_lower[-1], (15, 1)), (G_HOLD, 255.0), 0.9, False),
            ("drop_settle_closed", np.tile(tr_lower[-1], (8, 1)), 255.0, 0.25, False),
            ("drop_rise_out", tr_up_out, 255.0, 0.9, False),
            ("return_home", _interp_joints(q_hover, q_home, 25), 255.0, 1.0, False),
        ],
        fps,
    )

    print(f"  [feeding] Final seated fork pos: {np.round(d.xpos[fork_bid], 4).tolist()}", flush=True)
    for rr in (r_ext, r_rgb, r_dep):
        rr.close()
    writer.release()
    print(f"DONE! Saved clean feeding demo video to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("feeding", "drinking"), default="feeding")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18088")
    ap.add_argument("--no-sam3", action="store_true")
    args = ap.parse_args()

    active_sam3 = "" if args.no_sam3 else (args.sam3_url if sam3_available(args.sam3_url) else "")
    if args.mode == "feeding":
        out_path = args.out or (ROOT / "out/sim/flatbot_feeding_demo.mp4")
        return _record_feeding(out_path, args.fps, active_sam3)
    args.out = args.out or (ROOT / "out/sim/flatbot_drink_demo.mp4")

    ramms_sim = ROOT / "out/sim/ramms-sim"
    curobo_dir = ROOT.parent / "rammp-deployments/december_2026/config/robots/flatbot/curobo"
    kin = Chain((ROOT / "tests/arm_flatbot.urdf").read_text())
    poses_dir = ROOT / "tests/poses_flatbot"
    drink_poses_dir = DRINK_ROOT / "tests/poses_flatbot"

    dspec = DrinkSpec()
    xml_drink = build_dynamic_mjcf(
        "drinking",
        ROOT / "out/sim/flatbot_demo_drinking.xml",
        ramms_sim,
        curobo_dir,
        SiteSpec(),
        mug_pos=dspec.cup_xy,
    )
    m = mujoco.MjModel.from_xml_path(str(xml_drink))
    d = mujoco.MjData(m)
    arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]

    q_home = np.array(json.loads((poses_dir / "home.json").read_text())["joints_deg"], float)
    q_gaze = np.array(json.loads((drink_poses_dir / "drink_gaze.json").read_text())["joints_deg"], float)
    q_hold = np.array(json.loads((drink_poses_dir / "drink_hold.json").read_text())["joints_deg"], float)
    q_ddel = np.array(json.loads((drink_poses_dir / "drink_deliver.json").read_text())["joints_deg"], float)

    # Initialize cleanly at hover (drink_gaze)
    mujoco.mj_resetData(m, d)
    for idx, adr in enumerate(arm_qadr):
        d.qpos[adr] = np.radians(q_gaze[idx])
    _set_mouth_open(m, d, False)
    d.ctrl[:7] = np.radians(q_gaze)
    d.ctrl[7] = 255.0
    for _ in range(120):
        _set_mouth_open(m, d, False)
        mujoco.mj_step(m, d)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_s in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*fourcc_s), float(args.fps), (1280, 720))
        if writer.isOpened():
            print(f"VideoWriter opened ({fourcc_s}) -> {args.out}", flush=True)
            break
    assert writer.isOpened(), "Failed to open VideoWriter"

    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_ext = mujoco.Renderer(m, 720, 720)
    r_rgb = mujoco.Renderer(m, 360, 560)
    r_dep = mujoco.Renderer(m, 360, 560)
    r_dep.enable_depth_rendering()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.22, -0.18, 0.36]
    cam.distance = 1.62
    cam.azimuth = 135.0
    cam.elevation = -22.0

    # 1. Hover at drink_gaze and detect cup handle hole from wrist camera
    prev = _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, np.radians(q_gaze),
        [("1_hover_and_detect", np.tile(q_gaze, (5, 1)), 255.0, 1.0, False)],
        args.fps,
    )

    if active_sam3:
        hperc = perceive_sam3_from_xml(xml_drink, d.qpos.copy(), "drinking", sam3_url=active_sam3)
    else:
        hperc = perceive_target_from_xml(xml_drink, d.qpos.copy(), "drinking", ("cad_cup_holder_vis",))
    hp, hR = np.array(hperc["handle_p"], float), np.array(hperc["handle_R"], float)
    print(f"  detected handle hole ({hperc.get('source', 'sim')}): {np.round(hp, 4).tolist()} ({hperc['n_points']} depth pts)", flush=True)

    R_raw = hR @ rpy_matrix(math.pi, 0.0, math.pi / 2.0)
    R_grasp = _level_R(np.array([R_raw[0, 2], R_raw[1, 2], 0.0]), cam_up=True)
    p_pre = hp + hR @ np.asarray(dspec.pre_m, float)
    p_above = p_pre + np.array([0.0, 0.0, float(dspec.rise_m)])
    p_in_bot = hp + hR @ np.asarray(dspec.inside_bottom_m, float)
    p_in_top = hp + hR @ np.asarray(dspec.inside_top_m, float)
    p_lifted = hp + hR @ np.asarray(dspec.lifted_m, float)

    q_above = _best_ik(kin, p_above, R_grasp, [q_gaze, q_hold, *_drink_seeds("-y")])
    tr_down = _line_ik(kin, q_above, p_above, R_grasp, p_pre, R_grasp, steps=18)
    tr_in = _line_ik(kin, tr_down[-1], p_pre, R_grasp, p_in_bot, R_grasp, steps=22)
    tr_up_in = _line_ik(kin, tr_in[-1], p_in_bot, R_grasp, p_in_top, R_grasp, steps=12)
    tr_lift = _line_ik(kin, tr_up_in[-1], p_in_top, R_grasp, p_lifted, R_grasp, steps=25)
    tr_to_hold = _level_arc_ik(kin, tr_lift[-1], q_hold, steps=45)
    tr_to_del = _level_arc_ik(kin, tr_to_hold[-1], q_ddel, steps=45)

    G_OPEN = 0.0
    # 2. Move to pickup -> open gripper -> pickup -> rotate to face user
    prev = _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
        [
            ("2_above_pre", _interp_joints(q_gaze, q_above, 35), 255.0, 1.2, False),
            ("3_pre", tr_down, 255.0, 0.7, False),
            ("4_in_hole", tr_in, 255.0, 1.0, False),
            ("5_up_to_pocket", tr_up_in, 255.0, 0.6, False),
            ("6_open_gripper", np.tile(tr_up_in[-1], (20, 1)), (255.0, G_OPEN), 1.0, False),
            ("7_pickup_lift", tr_lift, G_OPEN, 1.4, False),
            ("8_rotate_to_hold", tr_to_hold, G_OPEN, 2.0, False),
            ("9_rotate_face_user", tr_to_del, G_OPEN, 2.2, False),
        ],
        args.fps,
    )

    # 3. Start open-mouth detection (closed -> open -> MediaPipe detects 3D mouth)
    _set_mouth_open(m, d, False)
    mujoco.mj_forward(m, d)
    fc = detect_face_from_xml(xml_drink, d.qpos.copy())
    print(f"  MediaPipe closed: MAR={fc.get('mar')}", flush=True)
    prev = _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
        [("10_mouth_detect_closed", np.tile(tr_to_del[-1], (10, 1)), G_OPEN, 1.8, False)],
        args.fps,
    )

    _set_mouth_open(m, d, True)
    mujoco.mj_forward(m, d)
    fo = detect_face_from_xml(xml_drink, d.qpos.copy())
    mouth = np.array(fo["mouth_xyz"], float) if fo.get("ok") else np.array(dspec.mouth)
    print(f"  MediaPipe open:   MAR={fo.get('mar')} mouth={np.round(mouth, 4).tolist()}", flush=True)

    p_del, R_del = kin.fk(tr_to_del[-1])
    ax = R_del[:, 2]
    p_near = (mouth - float(dspec.delivery_stop_m) * ax) - R_del @ np.asarray(dspec.tip_in_tool_m, float)
    tr_app = _line_ik(kin, tr_to_del[-1], p_del, R_del, p_near, R_del, steps=22)

    # 4. Detect open mouth -> move towards user -> wait 5 s to drink -> come back ->
    #    rotate back -> keep down cup -> close grippers -> back off -> go to home
    _record_segments(
        writer, m, d, r_ext, r_rgb, r_dep, wr_opt, cam, prev,
        [
            ("11_open_mouth_detected", np.tile(tr_to_del[-1], (10, 1)), G_OPEN, 0.8, True),
            ("12_move_towards_user", tr_app, G_OPEN, 1.4, True),
            ("13_wait_5s_to_drink", np.tile(tr_app[-1], (10, 1)), G_OPEN, 5.0, True),
            ("14_come_back", tr_app[::-1], G_OPEN, 1.3, False),
            ("15_rotate_to_hold", tr_to_del[::-1], G_OPEN, 2.2, False),
            ("16_rotate_to_table", tr_to_hold[::-1], G_OPEN, 2.0, False),
            ("17_keep_down_cup", tr_lift[::-1], G_OPEN, 1.4, False),
            ("18_close_grippers", np.tile(tr_up_in[-1], (20, 1)), (G_OPEN, 255.0), 0.9, False),
            ("19_down_in_hole", tr_up_in[::-1], 255.0, 0.5, False),
            ("20_back_off", tr_in[::-1], 255.0, 1.0, False),
            ("21_rise_clear", tr_down[::-1], 255.0, 0.7, False),
            ("22_go_to_home", _interp_joints(q_above, q_home, 45), 255.0, 1.8, False),
        ],
        args.fps,
    )

    for rr in (r_ext, r_rgb, r_dep):
        rr.close()
    writer.release()
    print(f"DONE! Saved clean drinking demo video to {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
