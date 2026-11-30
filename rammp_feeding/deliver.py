"""Food delivery, from where acquisition ends: the piece level, at food_detect_start's height over the bowl.

  swing    one cuRobo path carrying the piece to the delivery look: a fixed pose (rammp capture deliver), the utensil
           level toward the user, the camera on the user's face, the food out of its view of the mouth; planned to that
           pose in the arm shape the planner picks (the captured joints may sit inside its joint-limit margin)
  present  open loop: the mouth measured once, as it opens (the wrist camera, MediaPipe, its lips' depth), from the
           delivery look -- or, with no face or no usable mouth there, from the second look, delivery.second_look_m
           further -- then one straight move (the utensil turned toward the mouth by at most max_turn_deg) to
           delivery.stop_m short of it (position control, or compliant with delivery.approach_impedance set; a
           compliant path that takes a continuous joint across +-180 is refused). The mouth is measured on every
           delivery, wherever the user sits, and the planner's world has the user there from then on (the retract;
           deliver/mouth.json keeps it for a later --start-at bite / retract of this bite). Exit 7: the user did not
           open their mouth (declined); no usable mouth from either look: the presentation refused (8).
  bite     the force at the tool from the joint torques, against a baseline at rest: above bite_n for bite_hold_s,
           then until it settles (the user has let go), at most bite_settle_s
  retract  from in front of the delivery look (at the user, or a look): straight back to it (the approach reversed),
           never stopped on torque (moving away is the safe direction); then, from there or from anywhere else, one
           cuRobo path to food_detect_start that keeps the tip no further out from the base than where it starts or
           ends, the piece taken as still on the utensil
  Exit 4: no bite in bite_timeout_s (retracted with the piece).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from rammp_feeding import record, scene, sensing
from rammp_feeding.arm import Arm, MoveError, dps_for
from rammp_feeding.config import cfg
from rammp_feeding.geometry import axis, rot

log = logging.getLogger("rammp")
DL, G = cfg.delivery, cfg.guards.torque_step_nm


def swing(arm: Arm) -> None:
    """One planned path to the delivery look's pose, carrying, round the arm's base the short way: the utensil at most
    swing_max_tilt_deg off vertical (or 5 deg past where it starts)."""
    arm.travel(scene.captured("deliver"), "swing to the user", tilt_cap=float(DL.swing_max_tilt_deg), carrying=True,
               pose=True, short_way=True)


def measure_mouth(robot, arm: Arm, face, t_frame: float, rgb, out: Path | None, look: int) -> np.ndarray | None:
    """The mouth in the base frame from a frame taken here (the arm still), from its lips' depth; None if not usable."""
    from rammp_feeding.scene import cam_to_tool
    D = robot.cameras["camera"].depth_median(5, t_frame - 0.2, wait_s=1.5, min_frames=3)
    m = face.mouth(rgb, D, arm.cam)
    why = ("no face" if m is None else "its range is only from the face's size (no depth on the lips)"
           if m["source"] != "depth" else None)
    record.save_json(out, "face_%d.json" % look, dict(mouth=m, why=why))
    record.save_image(out, "look_%d.jpg" % look, rgb)
    record.save_npy(out, "depth_%d.npy" % look, D)
    if why is not None:
        log.info("    the mouth not usable from look %d (%s)", look, why)
        return None
    T, R = arm.tool()
    mouth = T + R @ cam_to_tool(m["cam_xyz"])
    log.info("    the mouth at (%.3f %.3f %.3f), %.0f mm from the camera", *mouth, 1000 * m["cam_xyz"][2])
    return mouth


def approach(arm: Arm, mouth: np.ndarray) -> None:
    q0 = arm.q()
    T0, R = arm.tool(q0)
    ax = axis(R)
    if abs(ax[2]) > float(DL.level_tol):
        raise MoveError("the utensil is not level -- swing first")
    tip0 = T0 + R @ arm.tip_tool
    dh = np.array([mouth[0] - tip0[0], mouth[1] - tip0[1]])
    yaw = math.degrees(math.atan2(ax[0] * dh[1] - ax[1] * dh[0], ax[0] * dh[0] + ax[1] * dh[1]))
    yaw = float(np.clip(yaw, -float(DL.max_turn_deg), float(DL.max_turn_deg)))
    Rg = rot("z", yaw) @ R
    goal_tip = mouth - float(DL.stop_m) * axis(Rg) + np.array([0, 0, float(DL.aim_dz_m)])
    Tg = goal_tip - Rg @ arm.tip_tool
    L = float(np.linalg.norm(Tg - T0))
    record.event("approach_goal", mouth=mouth, goal_tip=goal_tip, distance_m=L, yaw_deg=yaw)
    log.info("    stop: the tip %.0f mm short of the mouth, turned %.0f deg; %.0f mm to go", 1000 * float(DL.stop_m), yaw, 1000 * L)
    n = max(40, int(math.ceil(L / float(DL.approach_step_m))))
    path, err = arm.homotopy(q0, lambda s: (T0 + (Tg - T0) * s, rot("z", yaw * s) @ R), n)
    if path is None:
        raise MoveError("the approach: %s -- the user out of reach from here" % err)
    arm.check_world(path, "approach", inside=("user",), carrying=True)
    arm.run(path, "approach", dps=dps_for(path, L, float(DL.approach_mps)), torque_limit=float(G.approach),
            impedance=DL.get("approach_impedance"))
    log.info("    presented: the tip %.0f mm from the mouth", 1000 * np.linalg.norm(mouth - arm.tip()))


def _last_mouth_file() -> Path:
    from rammp_feeding.config import state_dir
    return state_dir() / "last_mouth.json"


def _save_mouth(mouth: np.ndarray, out: Path | None) -> None:
    payload = dict(mouth=[float(v) for v in mouth], t=time.time())
    record.save_json(out, "mouth.json", payload)
    try:
        _last_mouth_file().write_text(json.dumps(payload, indent=1))
    except OSError:
        pass


def _load_mouth(out: Path | None) -> np.ndarray | None:
    for p in ([out / "mouth.json"] if out is not None else []) + [_last_mouth_file()]:
        if p.exists():
            try:
                return np.array(json.loads(p.read_text())["mouth"], float)
            except (ValueError, KeyError, OSError):
                pass
    return None


def wait_before_approach(robot, seconds: float) -> None:
    """Standardized countdown wait (e.g. 5 s for drinking) before moving toward the mouth; checks cancel at 20 Hz."""
    seconds = float(seconds)
    if seconds <= 0.0:
        return
    log.info("    waiting %.1f s before approaching the mouth", seconds)
    t_end = time.time() + seconds
    while time.time() < t_end:
        robot.check()
        time.sleep(0.05)


def observe_mouth(robot, arm: Arm, face, out: Path | None, wait_open: bool = True,
                  open_timeout_s: float | None = None) -> tuple[int, np.ndarray | None]:
    """Find the face from look 1 (or look 2), optionally wait for an open mouth, and return (rc, mouth_xyz).
    rc == 0 with mouth_xyz on success; rc == 7 if the user did not open their mouth; raises MoveError if no usable mouth."""
    cam = robot.cameras["camera"]
    for look in (1, 2):
        if look == 2:
            T, R = arm.tool()
            sl = DL.get("second_look_m", None)
            shift = np.array([0.0, -0.050 * (scene.user_y_sign() or 1.0), 0.0] if sl is None else sl, float)
            arm.straight(T + shift, R, float(DL.look_mps), "to the second look",
                         carrying=True)
        face.orient(scene.camera_pose(arm)[1])
        if not face.find(cam, float(DL.face_find_s)):
            log.info("    no face in view from look %d", look)
            continue
        if wait_open:
            got = face.wait_open(cam, float(DL.open_mouth_timeout_s if open_timeout_s is None else open_timeout_s), out)
            if got is None:
                return 7, None
        else:
            got = cam.frame()
        mouth = measure_mouth(robot, arm, face, got[0], got[1], out, look)
        if mouth is not None:
            scene.measured_mouth(mouth, axis(arm.tool()[1]))   # the user in the planner's world from here on
            _save_mouth(mouth, out)
            return 0, mouth
    raise MoveError("no usable mouth from either look")


def present(robot, arm: Arm, face, out: Path | None, wait_open: bool = True, open_timeout_s: float | None = None,
            pre_approach_wait_s: float | None = None) -> int:
    rc, mouth = observe_mouth(robot, arm, face, out, wait_open, open_timeout_s)
    if rc != 0 or mouth is None:
        return rc
    wait_s = float(DL.get("pre_approach_wait_s", 0.0) if pre_approach_wait_s is None else pre_approach_wait_s)
    wait_before_approach(robot, wait_s)
    approach(arm, mouth)
    return 0


def bite(robot, arm: Arm, timeout_s: float, settle_s: float | None = None) -> int:
    """Wait (read-only) for the bite: the tip force above bite_n for bite_hold_s. 4 = no bite."""
    def sample(after):
        while True:
            s = robot.joint_sample()
            if s[0] > after:
                return s
            time.sleep(0.003)
    t, last = time.time(), 0.0
    base = []
    while len(base) < int(DL.bite_baseline_samples):
        last, _, tau = sample(last)
        base.append(tau)
    base = np.median(base, axis=0)
    q = arm.q()
    log.info("    waiting up to %.0f s for the bite (> %.1f N for %.2f s)", timeout_s, float(DL.bite_n), float(DL.bite_hold_s))
    above, peak, trace = None, 0.0, []
    while time.time() - t < timeout_s:
        last, _, tau = sample(last)
        f = float(np.linalg.norm(arm.tool_force(tau - base, q)))
        peak = max(peak, f)
        trace.append((last - t, f))
        if f <= float(DL.bite_n):
            above = None
        elif above is None:
            above = last
        elif last - above >= float(DL.bite_hold_s):
            log.info("    BITE (%.1f N)", peak)
            t_bite, n = time.time(), int(DL.bite_baseline_samples)
            while time.time() - t_bite < float(DL.bite_settle_s if settle_s is None else settle_s):   # the user lets go
                last, _, tau = sample(last)
                trace.append((last - t, float(np.linalg.norm(arm.tool_force(tau - base, q)))))
                if len(trace) > n and max(f for _, f in trace[-n:]) < float(DL.bite_n):
                    break
            log.info("    settled after %.1f s", time.time() - t_bite)
            record.save_arrays("bite", trace=np.array(trace))
            return 0
    record.save_arrays("bite", trace=np.array(trace))
    log.info("    no bite in %.0f s (peak %.1f N)", timeout_s, peak)
    return 4


def retract(robot, arm: Arm) -> None:
    R_ = DL.retract
    T0, R0 = arm.tool()
    Te, Re = arm.tool(scene.captured("deliver"))
    ahead = float((T0 - Te) @ axis(Re))                  # how far in front of the delivery look, along its utensil
    if abs(axis(R0)[2]) <= float(DL.level_tol) and ahead > float(cfg.motion.arrived_m):   # at the user: back the way
        arm.straight(Te, Re, float(R_.back_off_mps), "back to the delivery look", inside=("user",), carrying=True,
                     torque_stop=False)                 # (back the way it came)
    goal = scene.overlook_joints(arm)
    reach = max(math.hypot(*arm.tip()[:2]), math.hypot(*arm.tip(goal)[:2])) + float(R_.reach_margin_m)
    arm.travel(goal, "back to food_detect_start", max_reach_m=reach, carrying=True, short_way=True)


def deliver(robot, arm: Arm, face, out: Path | None, stop_after: str = "", start_at: str = "swing",
            wait_open: bool = True, open_timeout_s: float | None = None, bite_timeout_s: float | None = None,
            settle_s: float | None = None, step=None) -> int:
    """swing -> look -> approach (alias: present) -> bite -> retract.
    4: no bite (retracted); 7: declined (retracted); 8: the presentation refused (retracted)."""
    stages = ["swing", "look", "approach", "bite", "retract"]
    norm_start = "look" if start_at == "present" else start_at
    norm_stop = "approach" if stop_after == "present" else stop_after
    run = stages[stages.index(norm_start):]
    step = step or (lambda name: None)
    mouth = None
    if "look" not in run:
        mouth = _load_mouth(out)
        if mouth is not None:
            scene.measured_mouth(mouth, axis(arm.tool()[1]))
    if "swing" in run:
        step("swing")
        swing(arm)
        if norm_stop == "swing":
            return 0
    if "look" in run and "approach" in run and norm_stop != "look":
        # Classic combined present path (retracting on decline/refusal for safety)
        step("present")
        try:
            rc = present(robot, arm, face, out, wait_open, open_timeout_s)
        except MoveError as e:
            log.info("    the presentation stopped (%s) -- retracting", e)
            record.event("present_refused", why=str(e))
            step("retract")
            retract(robot, arm)
            return 8
        if rc == 7:
            log.info("    no open mouth -- not approaching; retracting")
            step("retract")
            retract(robot, arm)
            return 7
        if norm_stop == "approach":
            return 0
    else:
        if "look" in run:
            step("look")
            rc, mouth = observe_mouth(robot, arm, face, out, wait_open, open_timeout_s)
            if rc == 7:
                log.info("    no open mouth -- stopping at delivery look")
                return 7
            if norm_stop == "look":
                return 0
        if "approach" in run:
            step("approach")
            if mouth is None:
                mouth = _load_mouth(out)
            if mouth is None:
                raise MoveError("no measured mouth yet -- run `rammp deliver --start-at look --stop-after look` first")
            wait_before_approach(robot, float(DL.get("pre_approach_wait_s", 0.0)))
            approach(arm, mouth)
            if norm_stop == "approach":
                return 0
    if "bite" in run:
        step("bite")
        rc = sensing.now().bite(robot, arm, float(DL.bite_timeout_s if bite_timeout_s is None else bite_timeout_s),
                                settle_s)
        if norm_stop == "bite":
            return rc
        step("retract")
        retract(robot, arm)
        return rc
    step("retract")
    retract(robot, arm)
    return 0
