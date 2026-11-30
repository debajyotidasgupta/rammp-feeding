"""rammp -- the feeding module's one command (ros2 run rammp_feeding rammp <command>; under sheppy: rammp feed).

    rammp check                    the arm, the planner, SAM3 and the cameras answer; where the arm is; what the site
                                   has not yet measured or captured. Never moves.
    rammp state                    where the arm is: joints, tool, utensil tip and tilt. Never moves.
    rammp home [--direct [--dps D]]   to feeding_start (a cuRobo path, from anywhere; --direct: one joint move, no
                                   planner -- only for a workspace someone has checked is clear)
    rammp detect [--plan]          to food_detect_start, the wrist camera centred on the bowl: first on the scene
                                   camera's reading, then on the bowl the wrist camera measures from there (cuRobo
                                   paths; --plan: the first, planned only)
    rammp perceive                 at food_detect_start: the target piece (a new bite). Never moves.
    rammp acquire [--stop-after over|hover30|hover10|plunge] [--start-at over|scoop]
    rammp rise                     after a hover: straight back up to the overlook height
    rammp deliver [--stop-after swing|present|bite] [--start-at swing|present|bite|retract] [--no-wait-open]
    rammp retract                  from the user back to food_detect_start
    rammp feed [--bites N]         the loop: bite after bite until the bowl is empty or the user declines
    rammp locate-scene             the bowl and the table from the scene camera (state_dir/scene_state.json); with no
                                   scene camera, the site's own bowl (perception.scene.use). Never moves.
    rammp calibrate-wrist [--plan | --board]   the wrist camera's mount and the utensil's pixels, from a printed
                                   ChArUco board laid under the utensil or standing in front of it (from
                                   feeding_start, a few poses round it and back; --plan: the route, nothing moves;
                                   --board: the sheet to print, runs_dir/charuco_board.pdf)
    rammp calibrate-scene          the scene camera's pose through the same board, where both cameras see it (from
                                   feeding_start, the wrist camera's route over it and back; after calibrate-wrist)
    rammp capture home|overlook|deliver|fork_look   the arm's joints now as feeding_start / food_detect_start's arm
                                   shape / the delivery look / over the fork's stand (state_dir). Never moves.
    rammp pick-fork [--start-at S] [--stop-after S]   from feeding_start: the fork picked up from its stand
                                   (utensil.pick), then home; its steps look, hover, in, hold, lift, out
                                   (rammp_feeding/fork.py)
    rammp put-fork [--start-at S] [--stop-after S]    the fork back on its stand, then home; its steps back, lower,
                                   release, up
    rammp find-fork                at fork_look: the opening on the fork's block, and whether the way in is reachable.
                                   Never moves.
    rammp move DX DY DZ [--into W] the tool straight by (DX, DY, DZ) m, base frame (rammp_feeding/jog.py: one slow move,
                                   checked against the world; --into bowl,stand,user: what it goes into)
    rammp up D | down D [--into W] straight up / down D m
    rammp turn DEG                 turned DEG about the vertical through the tip (counter-clockwise seen from above)
    rammp point-down               turned about the tip until the tool points straight down
    rammp joint J DEG              joint J (1..7) alone by DEG
    rammp tip DX DY                the utensil's tip seen DX, DY m (base frame) from where the tip model puts it, at the
                                   arm's pose now: tip_px moved to match (state_dir/wrist_mount.json). Never moves.
    rammp gripper open|close       open: the fork held; close: not held (in the opening after a stopped step: that step
                                   by hand; else setting up -- the block hung on the closed fingers by hand, or taken
                                   off)
    rammp setup [step ...]         after the arm moved against the table, the bowl or the user: each step in turn
                                   (site, home, scene, overlook, bowl, deliver); Enter runs it, s skips it

Exit codes: 0 done (feed: also when the bowl is empty or the user declines); 1 stopped or refused (the arm stationary
where it stopped); 3 the bowl is empty (perceive); 4 no bite (deliver, feed: retracted with the piece); 5 food left
but none pickable (perceive, feed); 7 the user declined (deliver: retracted); 8 the presentation refused (deliver,
feed: retracted).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np

from rammp_feeding import jog, record, scene
from rammp_feeding.config import CAPTURES, cfg, state_dir
from rammp_feeding.fork import PICK_STEPS, PUT_STEPS
from rammp_feeding.jog import ARGS as JOG_ARGS

log = logging.getLogger("rammp")
# --stop-after / --start-at per command (empty: the whole command / from its first stage)
STAGES = dict(acquire=(("over", "hover30", "hover10", "plunge"), ("over", "scoop")),
              deliver=(("swing", "look", "approach", "present", "bite"),
                       ("swing", "look", "approach", "present", "bite", "retract")))
STAGES.update({"pick-fork": (PICK_STEPS, PICK_STEPS), "put-fork": (PUT_STEPS, PUT_STEPS)})
TIP_FREE = ("check", "state", "capture", "calibrate-wrist", "gripper")   # (and home --direct): no tip model, no wrist
                                                                          # camera
POSES = CAPTURES + ("fork_look",)                   # rammp capture: the site's poses, and over the fork's stand


def _robot():
    from rammp_feeding.ros import Robot
    from rammp_feeding.scene_camera import in_use
    return Robot(roles=("camera", "scene_camera") if in_use() else ("camera",))


def report(arm, what: str) -> None:
    from rammp_feeding.geometry import tilt_deg
    q = arm.q()
    T, R = arm.tool(q)
    log.info("  %-18s joints %s", what, " ".join("%7.2f" % v for v in q))
    tip = ", tip (%.4f %.4f %.4f)" % tuple(arm.tip(q)) if arm.tip_tool is not None else ""
    log.info("  %-18s tool (%.4f %.4f %.4f)%s, utensil %.1f deg off vertical", "", *T, tip, tilt_deg(R))
    record.event("at", name=what, joints=q, tool=T)


def home_tilt_cap(*ends) -> float | None:
    """motion.home_max_tilt_deg for a planned move that starts or ends at feeding_start (a home holding the utensil
    level: the planner's paths between it and the bowl turn it through tines-up), else None: the usual limit."""
    from rammp_feeding.geometry import max_step
    cap = cfg.motion.get("home_max_tilt_deg", None)
    home = scene.captured("home")
    return None if cap is None or not any(max_step(q, home) <= float(cfg.motion.near_pose_deg) for q in ends) else float(cap)


def detect(robot, arm, plan: bool = False) -> None:
    """To food_detect_start, the wrist camera centred on the bowl: on the first look's reading (coarse), then on the
    bowl as the wrist camera measures it from there (fine). Both moves end settled onto food_detect_start's joints: the
    utensil as the captured overlook holds it, the camera looking down."""
    from rammp_feeding.scene_camera import refine
    ws = scene.workspace()
    log.info("  the bowl at (%.3f, %.3f), table z %.3f (the first look, %s)", *ws["bowl_xy"], ws["table_z"], ws["when"])
    arm.travel(scene.overlook_joints(arm), "to look at the bowl", go=not plan, tilt_cap=home_tilt_cap(arm.q()))
    if plan:
        return
    refine(robot, arm)
    arm.travel(scene.overlook_joints(arm), "to food_detect_start")


def home(robot, arm, direct: bool = False, dps: float | None = None) -> None:
    """To feeding_start: a planned path, ending settled onto its joints (the utensil tilted on the way as far as
    motion.home_max_tilt_deg allows); --direct: one joint move, no planner -- only for a workspace someone has checked
    is clear (the line can pass close to the table)."""
    if direct:
        arm.goto(scene.captured("home"), "direct to feeding_start", dps=dps or float(cfg.motion.direct_dps))
        return
    goal = scene.captured("home")
    arm.travel(goal, "to feeding_start", tilt_cap=home_tilt_cap(goal))


def perceive_target(robot, arm) -> tuple[int, dict | None]:
    """A new bite's target: (0, the target), or (NoTarget's code, None)."""
    from rammp_feeding import sensing
    from rammp_feeding.perception import NoTarget
    record.bite()
    try:
        return 0, sensing.now().target(robot, arm, record.stage("perceive"))
    except NoTarget as e:
        log.info("  %s", e)
        return e.rc, None


def perceive(robot, arm) -> int:
    return perceive_target(robot, arm)[0]


def _target() -> dict:
    p = record.latest_bite() / "perceive" / "target.json"
    if not p.exists():
        raise FileNotFoundError("the latest bite (%s) has no target -- rammp perceive" % p.parent.parent)
    return json.loads(p.read_text())


def feed(robot, arm, face, bites: int) -> int:
    from rammp_feeding.acquire import acquire
    from rammp_feeding.deliver import deliver
    from rammp_feeding.scene_camera import locate
    locate(robot, record.session("feed"))
    detect(robot, arm)
    n = 0
    while n < bites:
        t0 = time.time()
        log.info("\n== bite %d  %s", n + 1, time.strftime("%H:%M:%S"))
        rc, target = perceive_target(robot, arm)
        if rc == 3:
            log.info("the bowl is empty")
            break
        if rc != 0:
            log.info("food left but none pickable -- stopping")
            home(robot, arm)
            return rc
        acquire(robot, arm, target, record.stage("acquire"))
        rc = deliver(robot, arm, face, record.stage("deliver"))
        if rc in (4, 7, 8):
            log.info({4: "no bite: the piece may still be on the utensil -- stopping", 7: "the user declined",
                      8: "the presentation was refused -- stopping"}[rc])
            home(robot, arm)
            return 0 if rc == 7 else rc
        n += 1
        log.info("== bite %d done in %.0f s", n, time.time() - t0)
        record.event("bite_done", n=n, seconds=round(time.time() - t0, 1))
    home(robot, arm)
    return 0


def check(robot, arm) -> int:
    """What the module needs from the stack, each as it is served, and from the site (its measurements, poses and the
    scene camera's pose). Never moves."""
    from rammp_feeding import config
    from rammp_feeding.config import unmeasured
    from rammp_feeding.scene import tip_in_tool
    bad = 0

    def row(ok, name, text, warn=False):
        nonlocal bad
        bad += not ok and not warn
        log.info("  %-4s %-14s %s", "OK" if ok else "WARN" if warn else "FAIL", name, text)
    try:
        report(arm, "the arm")
        row(not robot.estopped, "arm", "e-stop ENGAGED" if robot.estopped else "joint states streaming, e-stop clear")
        row(not robot.arbitration or any(robot.token), "arbitration", "enforced, no token (RAMMP_ARM_TOKEN)"
            if robot.arbitration and not any(robot.token) else "enforced, token held" if robot.arbitration else "disabled")
    except Exception as e:  # noqa: BLE001
        row(False, "arm", str(e))
    row(True, "robot model", "%s, rooted at %s" % (cfg.ros.robot_description, arm.kin.base))
    for name, client in (("trajectories", robot._exec), ("planner", robot._plan)):
        row(client.wait_for_server(timeout_sec=2.0), name, "action server up")
    for name, client in (("planner world", robot._world), ("sam3", robot._detect)):
        row(client.wait_for_service(timeout_sec=2.0), name, "service up")
    row(robot.planner_listens(), "planner reset", "the planner listens on %s (its own world back after ours)"
        % cfg.ros.planner_reset)
    missing = unmeasured()
    try:
        if missing:
            raise RuntimeError("not yet: %s (local.yaml, rammp calibrate-wrist: docs/porting.md)" % ", ".join(missing))
        row(True, "measured", "the utensil tip at %s m in the tool frame"
            % np.round(tip_in_tool(robot.camera_model("camera")), 4).tolist())
    except Exception as e:  # noqa: BLE001
        row(False, "measured", str(e))
    poses = [n for n in CAPTURES if not (state_dir() / (n + ".json")).exists()]
    row(not poses, "poses", "captured: %s" % ", ".join(CAPTURES) if not poses else "not captured: %s (rammp capture)"
        % ", ".join(poses))
    from rammp_feeding import scene_camera
    if not scene_camera.in_use():
        row(True, "scene camera", "not used (perception.scene.use false): each meal's first look is over "
            "workspace.bowl_centre_m (%.3f, %.3f)" % tuple(cfg.workspace.bowl_centre_m or (float("nan"),) * 2))
    else:
        try:
            scene_camera.extrinsic(robot)
            row(True, "scene pose", "from the robot's /tf_static (pose_from: platform)" if scene_camera.from_platform()
                else "measured (state_dir/scene_extrinsic.json)")
        except Exception as e:  # noqa: BLE001
            row(False, "scene pose", "not measured (rammp calibrate-scene)" if not scene_camera.from_platform()
                else "not on /tf_static: %s" % e)
    for u in config.UNREADABLE:                        # loaded as if missing
        row(False, "state file", "unreadable, ignored: %s" % u)
    for role, cam in robot.cameras.items():
        try:
            cam.frame(wait_s=5.0)                  # (the first frames after discovery can take a few seconds)
            cam.depth_median(3, time.time() - 1.0, wait_s=5.0, min_frames=1)   # (streaming at all)
            m = robot.camera_model(role)
            row(True, role, "colour + depth streaming; camera_info %dx%d, depth -> colour from /tf_static"
                % (m.colour.width, m.colour.height))
        except Exception as e:  # noqa: BLE001
            row(False, role, str(e))
    return 1 if bad else 0


def main(argv=None) -> int:
    raw_args = sys.argv[1:] if argv is None else list(argv)
    if raw_args and raw_args[0] == "certify":
        from rammp_feeding.certify import main as certify_main
        return certify_main(raw_args[1:])
    if raw_args and raw_args[0] == "site":
        from rammp_feeding.site import main as site_main
        return site_main(raw_args[1:])
    ap = argparse.ArgumentParser(prog="rammp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "state", "home", "detect", "perceive", "acquire", "rise", "deliver",
                                        "retract", "feed", "locate-scene", "calibrate-scene", "calibrate-wrist",
                                        "capture", "setup", "pick-fork", "put-fork", "find-fork", "gripper", "tip",
                                        *JOG_ARGS])
    ap.add_argument("name", nargs="*", help="capture: " + " | ".join(POSES) + "; setup: its steps (default: all); "
                    "gripper: open | close; tip: DX DY (m); move: DX DY DZ (m); up, down: D (m); turn: DEG; "
                    "joint: J DEG")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--stop-after", default="", help="acquire: over | hover30 | hover10 | plunge; deliver: swing | "
                    "present | bite; pick-fork, put-fork: a step")
    ap.add_argument("--start-at", default="", help="acquire: over | scoop; deliver: swing | present | bite | retract; "
                    "pick-fork, put-fork: a step")
    ap.add_argument("--into", default="", help="move, up, down, turn, point-down, joint: what the move goes into "
                    "(bowl,stand,user)")
    ap.add_argument("--no-wait-open", action="store_true")
    ap.add_argument("--bites", type=int, default=99)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--dps", type=float, default=None)
    ap.add_argument("--board", action="store_true")
    a, _ = ap.parse_known_args(argv)               # (ros2 run / launch append their own --ros-args)
    stops, starts = STAGES.get(a.command, ((), ()))
    if a.stop_after and a.stop_after not in stops or a.start_at and a.start_at not in starts:
        ap.error("rammp %s: --stop-after %s, --start-at %s" % (a.command, " | ".join(stops) or "(none)",
                                                               " | ".join(starts) or "(none)"))
    from rammp_feeding.setup_steps import STEPS
    if a.command == "capture" and (len(a.name) != 1 or a.name[0] not in POSES):
        ap.error("rammp capture " + " | ".join(POSES))
    if a.command == "setup" and not set(a.name) <= set(STEPS):
        ap.error("rammp setup [%s ...]" % " | ".join(STEPS))
    if a.command == "gripper" and (len(a.name) != 1 or a.name[0] not in ("open", "close")):
        ap.error("rammp gripper open | close")
    if a.command in ("tip", *JOG_ARGS):
        try:
            nums = [float(v) for v in a.name]
        except ValueError:
            nums = []
        if a.command == "tip" and len(nums) != 2:
            ap.error("rammp tip DX DY (m, base frame: where the tip is seen, less where the model puts it)")
        if a.command in JOG_ARGS and len(nums) != JOG_ARGS[a.command]:
            ap.error("rammp move DX DY DZ | up D | down D | turn DEG | point-down | joint J DEG (m, deg)")
    into = tuple(w for w in a.into.split(",") if w)
    if not set(into) <= {"bowl", "stand", "user"}:
        ap.error("--into: bowl, stand, user (comma-separated)")
    import signal

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)           # docker stop / sheppy: as Ctrl-C, the move in flight cancelled
    record.setup_logging()
    if a.command == "calibrate-wrist" and a.board:     # the sheet to print: no robot needed
        from rammp_feeding.config import runs_dir
        from rammp_feeding.wrist_calibration import board_pdf
        board_pdf(runs_dir() / "charuco_board.pdf")
        log.info("  %s: print it at 100%% (actual size), measure a square", runs_dir() / "charuco_board.pdf")
        return 0
    record.session(a.command)
    from rammp_feeding.arm import Arm, MoveError
    robot = _robot()
    rc = 0
    try:
        # (the arm's model; the tip model -- the measurements and the wrist camera's camera_info -- wherever a command
        # uses it: not where the arm is, the direct move home, a capture, or the measurement of the camera's mount)
        if a.command == "find-fork":                 # (the wrist camera, without the fork's measurements)
            from rammp_feeding.fork import AtStand
            arm = Arm(robot, held=AtStand())
        elif a.command in JOG_ARGS:                  # (what the gripper holds: the fork, or the empty gripper)
            arm = Arm(robot, held=jog.held())
        else:
            arm = Arm(robot, measured=not (a.command in TIP_FREE or a.command == "home" and a.direct))
        from rammp_feeding.scene_camera import publish
        publish(robot)                             # our measured scene camera pose, on /tf_static
        c = a.command
        if c == "check":
            rc = check(robot, arm)
        elif c == "state":
            report(arm, "now")
        elif c == "home":
            home(robot, arm, a.direct, a.dps)
        elif c == "detect":
            detect(robot, arm, a.plan)
        elif c == "perceive":
            rc = perceive(robot, arm)
        elif c == "acquire":
            from rammp_feeding.acquire import acquire
            rc = acquire(robot, arm, _target(), record.stage("acquire"), a.stop_after, a.start_at or "over")
        elif c == "rise":
            from rammp_feeding.acquire import rise
            rise(arm)
        elif c in ("deliver", "retract", "feed"):
            from rammp_feeding.deliver import deliver
            from rammp_feeding import sensing
            face = sensing.now().face(arm) if c != "retract" else None
            if c == "feed":
                rc = feed(robot, arm, face, a.bites)
            else:
                rc = deliver(robot, arm, face, record.stage("deliver"), a.stop_after,
                             "retract" if c == "retract" else (a.start_at or "swing"), not a.no_wait_open)
        elif c == "locate-scene":
            from rammp_feeding.scene_camera import locate
            locate(robot, record.session("scene"))
        elif c == "calibrate-scene":
            from rammp_feeding.scene_camera import calibrate
            rc = 0 if calibrate(robot, arm) else 1
        elif c == "calibrate-wrist":
            from rammp_feeding.wrist_calibration import calibrate as calibrate_wrist
            rc = 0 if calibrate_wrist(robot, arm, a.plan) or a.plan else 1
        elif c == "capture":
            from rammp_feeding.setup_steps import capture
            capture(arm, a.name[0])
        elif c == "setup":
            from rammp_feeding.setup_steps import run
            rc = run(robot, arm, a.name or STEPS)
        elif c == "tip":
            from rammp_feeding.setup_steps import shift_tip
            shift_tip(arm, nums)
        elif c in JOG_ARGS:
            jog.run(arm, c, nums, into)
        elif c in ("pick-fork", "put-fork", "find-fork", "gripper"):
            from rammp_feeding import fork
            if c != "gripper" and not fork.used():
                raise RuntimeError("no stand to pick the fork from here (utensil.pick.use false)")
            g = fork.Gripper(robot.gripper, robot.gripper_position)
            if c == "pick-fork":
                log.info("  %s", fork.pick_up(robot, arm, g, out=fork.record_dir("pick_fork"), stop_after=a.stop_after,
                                              start_at=a.start_at))
            elif c == "put-fork":
                log.info("  %s", fork.put_down(robot, arm, g, stop_after=a.stop_after, start_at=a.start_at))
            elif c == "gripper":
                fork.by_hand(g, a.name[0] == "open")
            else:
                fork.look(robot, arm, fork.record_dir("find_fork"))
        if c in ("home", "detect", "rise", "retract", "acquire", "deliver", "pick-fork", "put-fork", *JOG_ARGS):
            report(arm, "now")
    except (MoveError, RuntimeError, OSError, ValueError) as e:      # (FileNotFoundError is an OSError)
        log.error("\n  STOPPED: %s", e)
        record.event("stopped", command=a.command, reason=str(e))
        rc = 1
    except KeyboardInterrupt:
        log.error("\n  interrupted -- the move in flight was cancelled")
        rc = 1
    finally:
        if getattr(robot, "world_pushed", False):  # the shared planner's own world back, for its other clients
            try:
                scene.restore_world(robot)
            except Exception as e:  # noqa: BLE001
                log.error("  the planner's own world was not restored (%s): it still holds ours", e)
        robot.close()
    record.event("done", command=a.command, rc=rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
