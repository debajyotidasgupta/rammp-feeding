"""Live CLOSED-LOOP interactive MuJoCo 3D viewer + live OAK-D Pro wrist-camera RGB/Seg/Depth feed window.

Instead of playing hardcoded ground-truth motions, this viewer:
  1. Moves to the perception look pose (`overlook` for feeding, `drink_gaze` for drinking, `fork_look` for fork).
  2. Captures live RGB + metric depth + segmentation from the OAK-D Pro `wrist_camera` in a helper call.
  3. Back-projects the segmented depth points into `arm_mount` 3D coordinates (calling production
     `rammp_drinking.handle.frame_from_points` for drinking, 3D food centroid for feeding, 3D pocket for fork).
  4. Plans and executes the approach, grasp/scoop, delivery, and put-back dynamically from the wrist-camera target!
  5. Opens a synchronized live `OAK-D Pro Wrist Camera Feed` window (RGB + Segmentation + Colorized Depth + 3D HUD)
     right beside the interactive 3D MuJoCo viewer.

Controls inside the 3D MuJoCo window:
  - Left-drag: orbit | Right-drag: pan | Scroll: zoom
  - `[` / `]`: cycle cameras (`free` -> `overview` -> `side_view` -> `closeup` -> `wrist_camera`)
  - Space: pause / resume | `C` / `F`: toggle contacts / contact forces
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rammp_feeding.certify import SiteSpec, _down_R, _level_R, margin_deg  # noqa: E402
from rammp_feeding.geometry import rot  # noqa: E402
from rammp_feeding.kinematics import Chain  # noqa: E402
from sim.flatbot_rollout import (  # noqa: E402
    _best_ik,
    _interp_joints,
    _line_ik,
    _unwrap_to_rad,
    build_dynamic_mjcf,
)


def _level_arc_ik(kin: Chain, q0: np.ndarray, q1: np.ndarray, steps: int = 55) -> np.ndarray:
    """Carry a held mug DEAD LEVEL (tool +y == +Z) smoothly without any IK branch jump."""
    from rammp_feeding.geometry import max_step

    p0, R0 = kin.fk(q0)
    p1, R1 = kin.fk(q1)
    r0, th0 = float(np.hypot(p0[0], p0[1])), math.atan2(p0[1], p0[0])
    r1, th1 = float(np.hypot(p1[0], p1[1])), math.atan2(p1[1], p1[0])
    yaw0 = math.atan2(R0[1, 2], R0[0, 2])
    yaw1 = math.atan2(R1[1, 2], R1[0, 2])
    dyaw = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi

    def _try_path(pos_fn) -> np.ndarray | None:
        path = [np.asarray(q0, float)]
        q_cur = np.asarray(q0, float)
        for k in range(1, steps + 1):
            s = k / steps
            p_s = pos_fn(s)
            yaw = yaw0 + s * dyaw
            R_s = _level_R(np.array([math.cos(yaw), math.sin(yaw), 0.0]), cam_up=True)
            qn = kin.ik(p_s, R_s, q_cur)
            if qn is None or max_step(q_cur, qn) > 10.0:
                return None
            q_cur = np.asarray(qn, float)
            path.append(q_cur)
        return np.array(path)

    # 1. Try smooth straight Cartesian carry first (keeps cup cleanly in front of user, away from armrests)
    res = _try_path(lambda s: (1.0 - s) * p0 + s * p1)
    if res is not None:
        return res

    # 2. Fallback: polar arc around base (strictly continuous, no branch jumps)
    for dth_sign in (-1, +1):
        dth = (th1 - th0) % (2 * math.pi)
        if dth_sign < 0:
            dth -= 2 * math.pi
        if abs(dth) > math.pi:
            continue
        res = _try_path(
            lambda s, dth=dth: np.array([
                ((1.0 - s) * r0 + s * r1) * math.cos(th0 + s * dth),
                ((1.0 - s) * r0 + s * r1) * math.sin(th0 + s * dth),
                (1.0 - s) * p0[2] + s * p1[2],
            ])
        )
        if res is not None:
            return res
    return _interp_joints(q0, q1, steps)


def _perceive_subproc(xml_path: Path, qpos: np.ndarray, mode: str, target_prefixes: tuple[str, ...]) -> dict:
    """Run closed-loop wrist-camera RGB+Depth+Seg perception in a clean subprocess (no macOS GL conflict with viewer)."""
    py = sys.executable
    if py.endswith("mjpython"):
        cand = Path(py).with_name("python")
        if cand.exists():
            py = str(cand)
    code = (
        "import json, sys, numpy as np; from pathlib import Path; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from sim.flatbot_wrist_window import perceive_target_from_xml; "
        f"res = perceive_target_from_xml(Path({str(xml_path)!r}), np.array({qpos.tolist()!r}), {mode!r}, {target_prefixes!r}); "
        "print(json.dumps(res))"
    )
    out = subprocess.check_output([py, "-c", code], text=True)
    return json.loads(out.strip().splitlines()[-1])


def _detect_face_subproc(xml_path: Path, qpos: np.ndarray) -> dict:
    """Run real MediaPipe FaceLandmarker + 3D lip depth on wrist_camera in a clean subprocess."""
    py = sys.executable
    if py.endswith("mjpython"):
        cand = Path(py).with_name("python")
        if cand.exists():
            py = str(cand)
    code = (
        "import json, sys, numpy as np; from pathlib import Path; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from sim.flatbot_wrist_window import detect_face_from_xml; "
        f"res = detect_face_from_xml(Path({str(xml_path)!r}), np.array({qpos.tolist()!r})); "
        "print(json.dumps(res))"
    )
    out = subprocess.check_output([py, "-c", code], text=True)
    return json.loads(out.strip().splitlines()[-1])


def _set_mouth_open(m: mujoco.MjModel, d: mujoco.MjData, is_open: bool) -> None:
    """Pin human_mouth_open_jnt slide joint: 0.0 -> OPEN mouth visible, 0.008 -> CLOSED mouth visible."""
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "human_mouth_open_jnt")
    if jid >= 0:
        d.qpos[m.jnt_qposadr[jid]] = 0.0 if is_open else 0.008
        d.qvel[m.jnt_dofadr[jid]] = 0.0


def _perceive_sam3_subproc(xml_path: Path, qpos: np.ndarray, mode: str, sam3_url: str) -> dict:
    """Run REAL Jetson SAM3 + OAK-D Pro metric depth back-projection in a clean subprocess."""
    py = sys.executable
    if py.endswith("mjpython"):
        cand = Path(py).with_name("python")
        if cand.exists():
            py = str(cand)
    code = (
        "import json, sys, numpy as np; from pathlib import Path; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from sim.flatbot_wrist_window import perceive_sam3_from_xml; "
        f"res = perceive_sam3_from_xml(Path({str(xml_path)!r}), np.array({qpos.tolist()!r}), {mode!r}, {sam3_url!r}); "
        "print(json.dumps(res))"
    )
    out = subprocess.check_output([py, "-c", code], text=True)
    return json.loads(out.strip().splitlines()[-1])


def _publish_state(
    state_path: Path,
    qpos: np.ndarray,
    phase: str,
    perception_text: str,
    sam3_dets: list[dict] | None = None,
) -> None:
    tmp = state_path.with_name(state_path.stem + "_tmp.npz")
    np.savez(
        tmp,
        qpos=qpos,
        phase=np.array(phase),
        perception=np.array(perception_text),
        sam3_json=np.array(json.dumps(sam3_dets or [])),
    )
    os.replace(tmp, state_path)


def _run_segment_list(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    viewer,
    arm_qadr: list[int],
    prev_cmd_rad: np.ndarray,
    segments: list[tuple[str, np.ndarray, float, float]],
    speed: float,
    state_path: Path,
    perception_text: str,
    mode: str,
    mouth_open: bool = False,
) -> np.ndarray:
    dt = m.opt.timestep
    for phase, traj_deg, grip_ctrl, dur_s in segments:
        if not viewer.is_running():
            break
        print(f"  [{mode}] {phase}", flush=True)
        # Unwrap continuous-joint ±180° crossings BEFORE sub-step interpolation so joints never spin 360°!
        traj_rad = np.unwrap(np.radians(traj_deg), axis=0)
        traj_rad = traj_rad + (
            np.arctan2(np.sin(traj_rad[0] - prev_cmd_rad), np.cos(traj_rad[0] - prev_cmd_rad))
            - (traj_rad[0] - prev_cmd_rad)
        )
        n_sim = max(20, int(round(dur_s / dt)))
        t_wall0 = time.perf_counter()
        for s in range(n_sim):
            if not viewer.is_running():
                break
            u = s / max(1, n_sim - 1)
            fidx = u * (len(traj_rad) - 1)
            i0 = int(fidx)
            i1 = min(len(traj_rad) - 1, i0 + 1)
            cmd_rad = (1.0 - (fidx - i0)) * traj_rad[i0] + (fidx - i0) * traj_rad[i1]
            prev_cmd_rad = cmd_rad
            d.ctrl[:7] = cmd_rad
            if isinstance(grip_ctrl, (tuple, list)):
                d.ctrl[7] = float(grip_ctrl[0]) + u * (float(grip_ctrl[1]) - float(grip_ctrl[0]))
            else:
                d.ctrl[7] = float(grip_ctrl)
            _set_mouth_open(m, d, mouth_open)
            mujoco.mj_step(m, d)
            if s % 10 == 0:
                viewer.sync()
                if s % 30 == 0:
                    _publish_state(state_path, d.qpos.copy(), phase, perception_text)
                target_t = t_wall0 + (s * dt) / max(0.1, speed)
                rem = target_t - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
        _publish_state(state_path, d.qpos.copy(), phase, perception_text)
    return prev_cmd_rad


def _run_feeding_cycle(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    viewer,
    kin: Chain,
    xml_path: Path,
    poses_dir: Path,
    arm_qadr: list[int],
    state_path: Path,
    speed: float,
    sam3_url: str = "",
) -> None:
    """Full end-to-end feeding flow:
    1. Fork pickup from holder (hover -> detect -> insert -> open grooved tips -> lift)
    2. Move to detect food pose (overlook) -> detect food pieces
    3. Bite loop (repeat while pieces remain):
       over -> pierce (plunge) -> scoop (-90 deg) -> turn to human -> MediaPipe open-mouth ->
       8 cm stop -> bite detector -> retract -> rotate back to overlook
    4. Bowl empty (0 pieces detected) -> drop off fork in holder -> release -> rise -> home!
    """
    hx, hy, hz = 0.50, 0.08, 0.377
    spec = SiteSpec(bowl_xy=(0.50, -0.10), glass_to_tip_m=0.285, holder_at=(hx, hy, hz))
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

    # Reset at home (fork standing inside black box on table, 2 food cubes in cup, welds off)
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
    prev = q0_rad.copy()

    # Step 1: Move home -> fork_look over black-box holder (52 deg L1 — super short, same branch!)
    ft_mj = np.array([0.0, 0.0, 0.0631])
    tip_tool = spec.tip_in_tool
    R_down = _down_R(0.0, 0.0)

    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("1_home", np.tile(q_home, (5, 1)), 255.0, 0.4),
            ("2_fork_look", _interp_joints(q_home, q_flook, 25), 255.0, 0.9),
        ],
        speed, state_path, "Moving over black-box holder to detect fork top opening with OAK-D Pro...", "feeding",
    )
    if not viewer.is_running():
        return

    if sam3_url:
        fperc = _perceive_sam3_subproc(xml_path, d.qpos.copy(), "fork", sam3_url)
    else:
        fperc = _perceive_subproc(xml_path, d.qpos.copy(), "fork", ("fork_block_wall_", "fork_opening_dark_vis"))
    if fperc.get("ok"):
        px, py = float(fperc["centroid"][0]), float(fperc["centroid"][1])
        src = f"REAL SAM3 ({fperc['label']} {fperc['score']:.2f}, {fperc['ms']:.0f}ms)" if fperc.get("source") == "sam3" else "WRIST CAM"
        ftext = f"{src} FORK OPENING: ({px:.3f}, {py:.3f}, {hz:.3f}) | err={math.hypot(px-hx, py-hy)*1000:.1f}mm"
        sam3_fork_dets = [{"label": fperc["label"], "score": fperc["score"], "box": fperc["box"]}] if fperc.get("source") == "sam3" else []
    else:
        px, py = hx, hy
        ftext = "WRIST CAM FORK: nominal holder"
        sam3_fork_dets = []
    print(f"  [feeding] {ftext}", flush=True)
    _publish_state(state_path, d.qpos.copy(), "2b_detect_fork (SAM3)", ftext, sam3_dets=sam3_fork_dets)
    if sam3_fork_dets and speed <= 2.0:
        time.sleep(0.8 / max(0.25, speed))

    # Plan fork pickup & straight-up vertical lift clear of the 148 mm black box (same J4<0 branch!)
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
    # Stage 2 of straight-up lift: fork tip rises STRAIGHT UP at (px, py) to 25 mm CLEAR above the 0.377 m box rim!
    p1_l, R1_l = kin.fk(tr_lift1[-1])
    tip1_z = float((p1_l + R1_l @ tip_tool)[2])
    tip_clear_z = hz + 0.025
    qc = tr_lift1[-1]
    tr_lift2_list = [qc]
    for s in np.linspace(0.0, 1.0, 20)[1:]:
        Rs = _down_R(0.0, 18.0 * s)
        ts = np.array([px, py, tip1_z + s * (tip_clear_z - tip1_z)])
        qn = kin.ik(ts - Rs @ tip_tool, Rs, qc)
        assert qn is not None
        qc = np.asarray(qn, float)
        tr_lift2_list.append(qc)
    tr_lift2 = np.array(tr_lift2_list)
    tr_lift_full = np.vstack([tr_lift1, tr_lift2[1:]])
    tr_lower = _line_ik(kin, tr_lift1[-1], p_lift1, R_down, p_seat, R_down, steps=16)
    tr_up_out = _line_ik(kin, tr_lower[-1], p_seat, R_down, p_hover, R_down, steps=15)
    G_HOLD = 135.0  # opens Solid_Gripper_Tip bumps firmly into 58 mm fork pocket grooves!

    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("3_fork_hover", _interp_joints(q_flook, q_hover, 20), 255.0, 0.8),
            ("4_fork_insert", tr_in, 255.0, 0.9),
            ("5_fork_lock_open", np.tile(tr_in[-1], (15, 1)), (255.0, G_HOLD), 0.8),
            ("6_fork_lift_straight_up", tr_lift_full, G_HOLD, 1.6),
            ("7_to_food_detect (overlook)", _interp_joints(tr_lift_full[-1], q_over, 25), G_HOLD, 1.0),
        ],
        speed, state_path, ftext, "feeding",
    )
    if not viewer.is_running():
        return

    # Step 2..N: Repeat bite loop until wrist camera detects 0 remaining food pieces!
    p_ov, R_ov = kin.fk(q_over)
    rim_z = spec.table_z + spec.bowl_height
    plunge_z = spec.table_z + spec.bowl_floor_above_table + spec.punch_floor_margin_m

    bite_num = 0
    while viewer.is_running() and bite_num < 4:
        found = None
        sam3_food_dets = []
        if sam3_url:
            fp = _perceive_sam3_subproc(xml_path, d.qpos.copy(), "feeding", sam3_url)
            if fp.get("ok"):
                fx, fy, fz = fp["centroid"]
                # Match SAM3 3D centroid to the nearest physical strawberry body in MuJoCo for pierce weld!
                dists = [float(np.linalg.norm(d.xpos[fb][:2] - np.array([fx, fy]))) for fb in food_bids]
                idx_f = int(np.argmin(dists))
                gname = f"food_geom_{idx_f + 1}"
                found = (idx_f, gname, fp)
                sam3_food_dets = [{"label": p["label"], "score": p["score"], "box": p["box"]} for p in fp.get("pieces", [])]
                if fp.get("bowl_box"):
                    sam3_food_dets.append({"label": "bowl", "score": fp["bowl_score"], "box": fp["bowl_box"]})
        else:
            for idx_f, gname in enumerate(("food_geom_1", "food_geom_2")):
                fp = _perceive_subproc(xml_path, d.qpos.copy(), "feeding", (gname,))
                if fp.get("ok"):
                    found = (idx_f, gname, fp)
                    break
        if found is None:
            src_e = f"REAL SAM3 ({fp.get('ms', 0):.0f}ms)" if sam3_url else "WRIST CAM"
            etext = f"{src_e}: BOWL EMPTY (0 strawberries remaining) -> dropping off fork in holder!"
            print(f"  [feeding] {etext}", flush=True)
            _publish_state(state_path, d.qpos.copy(), "bowl_empty_detect", etext)
            prev = _run_segment_list(
                m, d, viewer, arm_qadr, prev,
                [("bowl_empty_pause", np.tile(q_over, (5, 1)), G_HOLD, 0.8)],
                speed, state_path, etext, "feeding",
            )
            break

        bite_num += 1
        idx_f, gname, fp = found
        fx, fy, fz = fp["centroid"]
        if fp.get("source") == "sam3":
            ptext = (
                f"BITE {bite_num} | REAL SAM3: {fp['label']} ({fp['score']:.2f}, {fp['n_pieces']} left, {fp['ms']:.0f}ms) "
                f"@ ({fx:.3f}, {fy:.3f}, {fz:.3f})"
            )
        else:
            ptext = f"BITE {bite_num} | WRIST CAM FOOD ({gname}): ({fx:.3f}, {fy:.3f}, {fz:.3f}) | {fp['n_points']} depth pts"
        print(f"  [feeding] {ptext}", flush=True)
        _publish_state(state_path, d.qpos.copy(), f"bite{bite_num}_detect_food", ptext, sam3_dets=sam3_food_dets)
        if sam3_food_dets and speed <= 2.0:
            time.sleep(0.8 / max(0.25, speed))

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
            p_s = tip_s - R_s @ tip_tool
            qn = kin.ik(p_s, R_s, q_cur)
            assert qn is not None
            tr_scoop_list.append(np.asarray(qn, float))
            q_cur = np.asarray(qn, float)
        tr_scoop = np.array(tr_scoop_list)

        prev = _run_segment_list(
            m, d, viewer, arm_qadr, prev,
            [
                (f"bite{bite_num}_over_food", tr_to_over, G_HOLD, 0.9),
                (f"bite{bite_num}_pierce_food", tr_plunge, G_HOLD, 1.0),
            ],
            speed, state_path, ptext, "feeding",
        )
        if not viewer.is_running():
            return

        # Pierce: attach food cube cleanly onto fork tines at exact current relative pose (zero impulse!)
        fb = food_bids[idx_f]
        R_fk = d.xmat[fork_bid].reshape(3, 3)
        R_fb = d.xmat[fb].reshape(3, 3)
        p_rel = R_fk.T @ (d.xpos[fb] - d.xpos[fork_bid])
        R_rel = R_fk.T @ R_fb
        q_rel = np.zeros(4)
        mujoco.mju_mat2Quat(q_rel, R_rel.ravel())
        m.eq_data[eq_ids[idx_f], 0:3] = 0.0
        m.eq_data[eq_ids[idx_f], 3:6] = p_rel
        m.eq_data[eq_ids[idx_f], 6:10] = q_rel
        d.eq_active[eq_ids[idx_f]] = 1

        prev = _run_segment_list(
            m, d, viewer, arm_qadr, prev,
            [
                (f"bite{bite_num}_scoop_turn (-90 deg)", tr_scoop, G_HOLD, 1.6),
                (f"bite{bite_num}_turn_to_face", _interp_joints(tr_scoop[-1], q_del, 35), G_HOLD, 1.4),
            ],
            speed, state_path, ptext, "feeding",
        )
        if not viewer.is_running():
            return

        # Real MediaPipe open-mouth detection (closed -> wait -> open -> 8 cm stop)
        _set_mouth_open(m, d, False)
        mujoco.mj_forward(m, d)
        f_closed = _detect_face_subproc(xml_path, d.qpos.copy())
        closed_txt = (
            f"BITE {bite_num} | MEDIAPIPE: MAR={f_closed['mar']:.3f} (CLOSED) — waiting for open mouth..."
            if f_closed.get("ok") else "MEDIAPIPE: scanning for user face..."
        )
        print(f"  [feeding] {closed_txt}", flush=True)
        prev = _run_segment_list(
            m, d, viewer, arm_qadr, prev,
            [(f"bite{bite_num}_wait_closed_mouth", np.tile(q_del, (10, 1)), G_HOLD, 1.8)],
            speed, state_path, closed_txt, "feeding", mouth_open=False,
        )
        if not viewer.is_running():
            return

        _set_mouth_open(m, d, True)
        mujoco.mj_forward(m, d)
        f_open = _detect_face_subproc(xml_path, d.qpos.copy())
        if f_open.get("ok") and f_open.get("is_open"):
            mouth = np.array(f_open["mouth_xyz"], float)
            mtext = f"BITE {bite_num} | MEDIAPIPE OPEN MOUTH! MAR={f_open['mar']:.3f} -> approaching 8 cm stop"
        else:
            mouth = np.array(spec.mouth)
            mtext = f"BITE {bite_num} | MEDIAPIPE mouth nominal -> approaching 8 cm stop"
        print(f"  [feeding] {mtext}", flush=True)

        p_del, R_del = kin.fk(q_del)
        dv = mouth - (p_del + R_del @ tip_tool)
        app_dir = dv / max(1e-9, float(np.linalg.norm(dv)))
        p_present = (mouth - app_dir * spec.delivery_stop_m) - R_del @ tip_tool
        tr_approach = _line_ik(kin, q_del, p_del, R_del, p_present, R_del, steps=25)

        prev = _run_segment_list(
            m, d, viewer, arm_qadr, prev,
            [
                (f"bite{bite_num}_open_mouth_confirmed", np.tile(q_del, (8, 1)), G_HOLD, 0.7),
                (f"bite{bite_num}_approach_8cm", tr_approach, G_HOLD, 1.4),
                (f"bite{bite_num}_bite_detector", np.tile(tr_approach[-1], (10, 1)), G_HOLD, 1.2),
            ],
            speed, state_path, mtext, "feeding", mouth_open=True,
        )
        if not viewer.is_running():
            return

        dist_mm = float(np.linalg.norm(d.site_xpos[tip_sid] - mouth)) * 1000.0
        print(f"  [feeding] Bite {bite_num} taken! (tip->MediaPipe mouth = {dist_mm:.1f} mm) — retracting to overlook", flush=True)
        # Bite taken: release food cube from tines & clear it from scene!
        d.eq_active[eq_ids[idx_f]] = 0
        adr_f = m.jnt_qposadr[food_jids[idx_f]]
        dof_f = m.jnt_dofadr[food_jids[idx_f]]
        d.qpos[adr_f : adr_f + 3] = np.array([0.0, 0.0, -5.0])
        d.qvel[dof_f : dof_f + 6] = 0.0

        prev = _run_segment_list(
            m, d, viewer, arm_qadr, prev,
            [
                (f"bite{bite_num}_retract", tr_approach[::-1], G_HOLD, 1.0),
                (f"bite{bite_num}_rotate_to_overlook", _interp_joints(q_del, q_over, 35), G_HOLD, 1.5),
            ],
            speed, state_path, f"Bite {bite_num} taken — returning to overlook for next piece", "feeding", mouth_open=False,
        )

    if not viewer.is_running():
        return

    # Final stage: straight-down drop-off into black box holder, close tips, rise straight out, and return home!
    _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("drop_over_holder", _interp_joints(q_over, tr_lift_full[-1], 25), G_HOLD, 1.0),
            ("drop_straight_into_box", np.vstack([tr_lift2[::-1], tr_lower[1:]]), G_HOLD, 1.6),
            ("drop_close_release", np.tile(tr_lower[-1], (15, 1)), (G_HOLD, 255.0), 0.8),
            ("drop_settle_closed", np.tile(tr_lower[-1], (6, 1)), 255.0, 0.25),
            ("drop_rise_out", tr_up_out, 255.0, 0.9),
            ("return_home", _interp_joints(tr_up_out[-1], q_home, 25), 255.0, 1.0),
        ],
        speed, state_path, "Meal complete — fork dropped off in black-box holder, returned home", "feeding", mouth_open=False,
    )


def _run_drinking_cycle(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    viewer,
    kin: Chain,
    xml_path: Path,
    drink_poses_dir: Path,
    arm_qadr: list[int],
    state_path: Path,
    speed: float,
    sam3_url: str = "",
) -> None:
    drink_root = Path(drink_poses_dir).resolve().parent.parent
    if str(drink_root) not in sys.path:
        sys.path.insert(0, str(drink_root))
    from rammp_drinking.certify import DrinkSpec, _drink_seeds
    from rammp_feeding.geometry import rpy_matrix

    dspec = DrinkSpec()
    P_nom = dspec.grasp_poses()
    q_gaze = np.array(json.loads((drink_poses_dir / "drink_gaze.json").read_text())["joints_deg"], float)
    q_hold = np.array(json.loads((drink_poses_dir / "drink_hold.json").read_text())["joints_deg"], float)
    q_del = np.array(json.loads((drink_poses_dir / "drink_deliver.json").read_text())["joints_deg"], float)

    # Reset at drink_gaze
    q0_rad = np.radians(q_gaze)
    mujoco.mj_resetData(m, d)
    for idx, adr in enumerate(arm_qadr):
        d.qpos[adr] = q0_rad[idx]
    d.ctrl[:7] = q0_rad
    d.ctrl[7] = 255.0
    for _ in range(120):
        mujoco.mj_step(m, d)
    prev = q0_rad.copy()

    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [("1_drink_gaze", np.tile(q_gaze, (5, 1)), 255.0, 0.7)],
        speed, state_path, "At drink_gaze: running SAM3 + opening() hole segmentation on black handle...", "drinking",
    )
    if not viewer.is_running():
        return

    # LIVE CLOSED-LOOP WRIST-CAMERA PERCEPTION: REAL Jetson SAM3 (when connected) + production handle.frame_from_points() + hollow hole opening()!
    if sam3_url:
        hperc = _perceive_sam3_subproc(xml_path, d.qpos.copy(), "drinking", sam3_url)
    else:
        hperc = _perceive_subproc(xml_path, d.qpos.copy(), "drinking", ("cad_cup_holder_vis",))
    sam3_drink_dets = []
    if hperc.get("ok") and "handle_p" in hperc:
        hp = np.array(hperc["handle_p"], float)
        hR = np.array(hperc["handle_R"], float)
        # Compute grasp poses directly from the perceived hollow hole (hp, hR) — identical to handle.grasp_poses(h)!
        R_raw = hR @ rpy_matrix(math.pi, 0.0, math.pi / 2.0)
        fwd = np.array([R_raw[0, 2], R_raw[1, 2], 0.0])
        R_grasp = _level_R(fwd, cam_up=True)
        p_pre = hp + hR @ np.asarray(dspec.pre_m, float)
        p_above = p_pre + np.array([0.0, 0.0, float(dspec.rise_m)])
        p_in_bot = hp + hR @ np.asarray(dspec.inside_bottom_m, float)
        p_in_top = hp + hR @ np.asarray(dspec.inside_top_m, float)
        p_lifted = hp + hR @ np.asarray(dspec.lifted_m, float)
        hole_tag = "HOLE" if "opening_p" in hperc else "HANDLE"
        if hperc.get("source") == "sam3":
            htext = (
                f"REAL SAM3 ({hperc['label']} {hperc['score']:.2f}, {hperc['ms']:.0f}ms) {hole_tag}: "
                f"({hp[0]:.3f}, {hp[1]:.3f}, {hp[2]:.3f}) | {hperc['n_points']} depth pts"
            )
            sam3_drink_dets = [{"label": hperc["label"], "score": hperc["score"], "box": hperc["box"]}]
        else:
            htext = (
                f"WRIST CAM {hole_tag} -> grasp_poses(h): ({hp[0]:.3f}, {hp[1]:.3f}, {hp[2]:.3f}) "
                f"n={np.round(hR[:, 2], 2).tolist()} | {hperc['n_points']} depth pts"
            )
    else:
        R_grasp = P_nom["inside_top"][1]
        p_above, p_pre, p_in_bot, p_in_top, p_lifted = (
            P_nom["above_pre"][0], P_nom["pre"][0], P_nom["inside_bottom"][0], P_nom["inside_top"][0], P_nom["lifted"][0]
        )
        htext = "WRIST CAM: fallback to nominal handle"
    print(f"  [drinking] {htext}", flush=True)
    _publish_state(state_path, d.qpos.copy(), "1b_find_handle_hole (SAM3)", htext, sam3_dets=sam3_drink_dets)
    if sam3_drink_dets and speed <= 2.0:
        time.sleep(0.8 / max(0.25, speed))

    # Plan pick dynamically from wrist-camera segmented hollow hole!
    seeds = [q_gaze, q_hold, *_drink_seeds("-y")]
    q_above = _best_ik(kin, p_above, R_grasp, seeds)
    assert q_above is not None, f"above_pre IK failed for perceived hole {hp}"
    tr_down = _line_ik(kin, q_above, p_above, R_grasp, p_pre, R_grasp, steps=18)
    tr_in = _line_ik(kin, tr_down[-1], p_pre, R_grasp, p_in_bot, R_grasp, steps=22)
    tr_up_in = _line_ik(kin, tr_in[-1], p_in_bot, R_grasp, p_in_top, R_grasp, steps=12)
    tr_lift = _line_ik(kin, tr_up_in[-1], p_in_top, R_grasp, p_lifted, R_grasp, steps=25)
    tr_to_hold = _level_arc_ik(kin, tr_lift[-1], q_hold, steps=45)
    tr_to_del = _level_arc_ik(kin, tr_to_hold[-1], q_del, steps=45)

    G_HOLD = 0.0  # open fully until the outer bumps of Solid_Gripper_Tip_(2).stp lock flush into the handle grooves!
    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("2_above_pre (from hole seg)", _interp_joints(q_gaze, q_above, 35), 255.0, 1.3),
            ("3_pre (align to hole)", tr_down, 255.0, 0.8),
            ("4_in_hole (through window)", tr_in, 255.0, 1.1),
            ("4b_up_to_pocket (upper groove)", tr_up_in, 255.0, 0.7),
            ("5_open_grip (lock grooves)", np.tile(tr_up_in[-1], (20, 1)), (255.0, G_HOLD), 1.0),
            ("6_lift_cup (upright)", tr_lift, G_HOLD, 1.5),
            ("7_drink_hold (swing upright)", tr_to_hold, G_HOLD, 2.2),
            ("8_drink_deliver (straw -> mouth)", tr_to_del, G_HOLD, 2.4),
        ],
        speed, state_path, htext, "drinking",
    )
    if not viewer.is_running():
        return

    # LIVE REAL MEDIAPIPE FACE & OPEN-MOUTH DETECTION FROM OAK-D PRO WRIST CAMERA (SAME AS FEEDING!)
    # 1) Human initially has mouth CLOSED -> MediaPipe confirms face detected & MAR < 0.15 -> robot waits!
    _set_mouth_open(m, d, False)
    mujoco.mj_forward(m, d)
    f_closed = _detect_face_subproc(xml_path, d.qpos.copy())
    closed_txt = (
        f"MEDIAPIPE FACE DETECTED: MAR={f_closed['mar']:.3f} (MOUTH CLOSED) — waiting for open mouth..."
        if f_closed.get("ok") else "MEDIAPIPE: scanning for user face..."
    )
    print(f"  [drinking] {closed_txt}", flush=True)
    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [("8b_wait_closed_mouth (MediaPipe)", np.tile(tr_to_del[-1], (10, 1)), G_HOLD, 2.5)],
        speed, state_path, closed_txt, "drinking", mouth_open=False,
    )
    if not viewer.is_running():
        return

    # 2) Human OPENS mouth -> MediaPipe detects MAR > 0.15 + 3D lip depth -> plans straight forward approach!
    _set_mouth_open(m, d, True)
    mujoco.mj_forward(m, d)
    f_open = _detect_face_subproc(xml_path, d.qpos.copy())
    p_del, R_del = kin.fk(tr_to_del[-1])
    tip_tool = np.asarray(dspec.tip_in_tool_m, float)
    ax = R_del[:, 2]  # straw is parallel to +z_tool (wrist camera optical axis, same as feeding!)
    if f_open.get("ok") and f_open.get("is_open"):
        mouth_xyz = np.array(f_open["mouth_xyz"], float)
        goal_tip = mouth_xyz - float(dspec.delivery_stop_m) * ax
        p_near = goal_tip - R_del @ tip_tool
        mtext = (
            f"MEDIAPIPE OPEN MOUTH! MAR={f_open['mar']:.3f} (>0.15) | 3D mouth=({mouth_xyz[0]:.3f}, {mouth_xyz[1]:.3f}, {mouth_xyz[2]:.3f}) -> APPROACHING!"
        )
    else:
        p_near = p_del + ax * 0.12
        mtext = "MEDIAPIPE OPEN MOUTH (fallback nominal) -> APPROACHING!"
    print(f"  [drinking] {mtext}", flush=True)

    # Brief hold with open mouth confirmed before moving forward (matches open_mouth_hold_s)
    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [("8b_open_mouth_confirmed (MediaPipe)", np.tile(tr_to_del[-1], (10, 1)), G_HOLD, 1.0)],
        speed, state_path, mtext, "drinking", mouth_open=True,
    )
    if not viewer.is_running():
        return

    try:
        tr_app = _line_ik(kin, tr_to_del[-1], p_del, R_del, p_near, R_del, steps=22)
    except RuntimeError:
        tr_app = _line_ik(kin, tr_to_del[-1], p_del, R_del, p_del + ax * 0.10, R_del, steps=22)

    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("8c_approach_mouth (MediaPipe 3D)", tr_app, G_HOLD, 1.4),
            ("8d_sip_hold (straw at mouth)", np.tile(tr_app[-1], (10, 1)), G_HOLD, 2.0),
        ],
        speed, state_path, mtext, "drinking", mouth_open=True,
    )
    if not viewer.is_running():
        return

    _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("8e_retract_from_mouth", tr_app[::-1], G_HOLD, 1.3),
            ("9_return_hold", tr_to_del[::-1], G_HOLD, 2.4),
            ("9b_return_lifted", tr_to_hold[::-1], G_HOLD, 2.2),
            ("10_put_down (set cup on table)", tr_lift[::-1], G_HOLD, 1.5),
            ("11_release (close fingers)", np.tile(tr_up_in[-1], (20, 1)), (G_HOLD, 255.0), 0.9),
            ("11b_down_in_hole", tr_up_in[::-1], 255.0, 0.6),
            ("12_back_out (clear handle)", tr_in[::-1], 255.0, 1.0),
            ("13_up_and_gaze", _interp_joints(tr_down[-1], q_gaze, 30), 255.0, 1.2),
        ],
        speed, state_path, "Sip complete — returning cup upright to table", "drinking", mouth_open=False,
    )


def _run_fork_cycle(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    viewer,
    kin: Chain,
    xml_path: Path,
    poses_dir: Path,
    arm_qadr: list[int],
    state_path: Path,
    speed: float,
) -> None:
    spec = SiteSpec()
    hx, hy, hz = spec.holder_at
    q_look = np.array(json.loads((poses_dir / "fork_look.json").read_text())["joints_deg"], float)

    q0_rad = np.radians(q_look)
    mujoco.mj_resetData(m, d)
    for idx, adr in enumerate(arm_qadr):
        d.qpos[adr] = q0_rad[idx]
    d.ctrl[:7] = q0_rad
    d.ctrl[7] = 255.0
    for _ in range(100):
        mujoco.mj_step(m, d)
    prev = q0_rad.copy()

    prev = _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [("1_fork_look", np.tile(q_look, (5, 1)), 255.0, 0.7)],
        speed, state_path, "At fork_look: running SAM3 + depth on black fork opening...", "fork",
    )
    if not viewer.is_running():
        return

    fperc = _perceive_subproc(xml_path, d.qpos.copy(), "fork", ("fork_",))
    if fperc.get("ok"):
        px, py = float(fperc["centroid"][0]), float(fperc["centroid"][1])
        ftext = f"WRIST CAM PERCEIVED FORK OPENING: ({px:.3f}, {py:.3f}, {hz:.3f}) | {fperc['n_points']} depth pts"
    else:
        px, py = hx, hy
        ftext = "WRIST CAM: nominal holder"
    print(f"  [fork] {ftext}", flush=True)

    ft = spec.fingertips_in_tool
    best = None
    for yaw in (0.0, 180.0):
        R_down = _down_R(yaw, 0.0)
        p_hover = np.array([px, py, hz + spec.holder_above_m]) - R_down @ ft
        p_in = np.array([px, py, hz - spec.holder_insert_m]) - R_down @ ft
        p_lift = np.array([px, py, hz - spec.holder_insert_m + spec.holder_lift_m]) - R_down @ ft
        qh = _best_ik(kin, p_hover, R_down, [q_look, q_look + np.array([0, 0, 0, 0, 0, 0, 90]), q_look - np.array([0, 0, 0, 0, 0, 0, 90])])
        if qh is None:
            continue
        try:
            ti = _line_ik(kin, qh, p_hover, R_down, p_in, R_down, steps=25)
            tl = _line_ik(kin, ti[-1], p_in, R_down, p_lift, R_down, steps=30)
        except RuntimeError:
            continue
        wm = min(margin_deg(kin, q) for q in np.vstack([ti, tl]))
        if best is None or wm > best[0]:
            best = (wm, qh, ti, tl)
    assert best is not None
    _, q_hover, tr_in, tr_lift = best
    q_in, q_lift = tr_in[-1], tr_lift[-1]

    _run_segment_list(
        m, d, viewer, arm_qadr, prev,
        [
            ("2_hover (from wrist cam)", _interp_joints(q_look, q_hover, 30), 255.0, 1.2),
            ("3_insert", tr_in, 255.0, 1.3),
            ("4_hold_open (lock grooves)", np.tile(q_in, (10, 1)), 0.0, 1.0),
            ("5_lift_70mm", tr_lift, 0.0, 1.5),
            ("6_hold_lifted", np.tile(q_lift, (10, 1)), 0.0, 0.8),
            ("7_lower_seat", tr_lift[::-1], 0.0, 1.5),
            ("8_release_close", np.tile(q_in, (10, 1)), 255.0, 1.0),
            ("9_retract_up", tr_in[::-1], 255.0, 1.2),
            ("10_back_look", _interp_joints(q_hover, q_look, 30), 255.0, 1.2),
        ],
        speed, state_path, ftext, "fork",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live closed-loop MuJoCo viewer + live OAK-D Pro wrist-camera window.")
    ap.add_argument("--mode", choices=("feeding", "fork", "drinking"), default="feeding")
    ap.add_argument("--ramms-sim", type=Path, default=ROOT / "out/sim/ramms-sim")
    ap.add_argument("--curobo-dir", type=Path, default=ROOT.parent / "rammp-deployments/december_2026/config/robots/flatbot/curobo")
    ap.add_argument("--urdf", type=Path, default=ROOT / "tests/arm_flatbot.urdf")
    ap.add_argument("--poses-dir", type=Path, default=ROOT / "tests/poses_flatbot")
    ap.add_argument("--drink-poses-dir", type=Path, default=ROOT.parent / "rammp-drinking/tests/poses_flatbot")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-wrist-window", action="store_true", help="Disable the separate OAK-D Pro RGB+Depth window")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18088", help="Jetson SAM3 HTTP bridge URL (auto-detected)")
    ap.add_argument("--no-sam3", action="store_true", help="Disable remote Jetson SAM3 and use MuJoCo segmentation")
    args = ap.parse_args(argv)

    from sim.flatbot_wrist_window import sam3_available
    active_sam3 = "" if args.no_sam3 else (args.sam3_url if sam3_available(args.sam3_url) else "")
    if active_sam3:
        print(f"REAL JETSON SAM3 CONNECTED: {active_sam3}", flush=True)
    else:
        print("Remote SAM3 bridge not reachable — falling back to MuJoCo segmentation", flush=True)

    kin = Chain(args.urdf.read_text())
    xml_out = ROOT / f"out/sim/flatbot_live_{args.mode}.xml"

    if args.mode == "feeding":
        spec = SiteSpec(bowl_xy=(0.50, -0.10), glass_to_tip_m=0.285, holder_at=(0.50, 0.08, 0.377))
        xml = build_dynamic_mjcf("feeding_full", xml_out, args.ramms_sim, args.curobo_dir, spec)
    elif args.mode == "fork":
        spec = SiteSpec()
        hx, hy, hz = spec.holder_at
        tip_delta = 0.036 - float(spec.fingertips_in_tool[2])
        xml = build_dynamic_mjcf("fork_pick", xml_out, args.ramms_sim, args.curobo_dir, SiteSpec(holder_at=(hx, hy, hz - tip_delta)))
    else:
        drink_root = args.drink_poses_dir.resolve().parent.parent
        if str(drink_root) not in sys.path:
            sys.path.insert(0, str(drink_root))
        from rammp_drinking.certify import DrinkSpec
        dspec = DrinkSpec()
        xml = build_dynamic_mjcf("drinking", xml_out, args.ramms_sim, args.curobo_dir, SiteSpec(), mug_pos=dspec.cup_xy)

    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    arm_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i+1}")] for i in range(7)]

    state_path = Path(tempfile.gettempdir()) / f"flatbot_live_state_{args.mode}_{os.getpid()}.npz"
    wrist_proc = None
    if not args.no_wrist_window:
        py = sys.executable
        if py.endswith("mjpython"):
            cand = Path(py).with_name("python")
            if cand.exists():
                py = str(cand)
        wrist_proc = subprocess.Popen(
            [py, str(ROOT / "sim" / "flatbot_wrist_window.py"),
             "--xml", str(xml), "--state", str(state_path), "--mode", args.mode, "--parent-pid", str(os.getpid())]
        )

    print(f"Launching CLOSED-LOOP MuJoCo + OAK-D Pro Wrist Camera [{args.mode}]", flush=True)
    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            viewer.cam.lookat[:] = [0.22, -0.18, 0.36]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0
            viewer.opt.geomgroup[3] = 0

            cycle = 0
            while viewer.is_running():
                cycle += 1
                print(f"\n--- Closed-Loop Cycle {cycle} ({args.mode}) ---", flush=True)
                if args.mode == "feeding":
                    _run_feeding_cycle(m, d, viewer, kin, xml, args.poses_dir, arm_qadr, state_path, args.speed, sam3_url=active_sam3)
                elif args.mode == "drinking":
                    _run_drinking_cycle(m, d, viewer, kin, xml, args.drink_poses_dir, arm_qadr, state_path, args.speed, sam3_url=active_sam3)
                else:
                    _run_fork_cycle(m, d, viewer, kin, xml, args.poses_dir, arm_qadr, state_path, args.speed)
    finally:
        if wrist_proc is not None:
            wrist_proc.terminate()
        if state_path.exists():
            state_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
