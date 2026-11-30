"""Unified site configuration helper (rammp site show | set) shared by feeding and drinking.

Both rammp-feeding and rammp-drinking read the same `<state_dir>/local.yaml` (`/config/local.yaml` in Docker).
Run this before or between experiments to adjust fork holder, bowl, cup, table height, delivery offsets, or wait
times in one command — without editing YAML by hand — and optionally re-run the offline certifier immediately.

Examples:
  rammp site show
  rammp site set --table-z 0.229 --bowl 0.50 -0.10 --fork-offset -0.0054 -0.0071 0.0
  rammp site set --drink-wait 5.0 --drink-stop 0.10 --drink-sip 10.0
  rammp site set --bowl 0.54 -0.02 --certify --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from rammp_feeding import config as feeding_config
from rammp_feeding.config import cfg, state_dir


def _local_path() -> Path:
    return state_dir() / "local.yaml"


def _load_local(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError("%s is not a YAML mapping" % path)
    return data


def _set_nested(d: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def _save_local(path: Path, data: dict[str, Any]) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.exists():
        backup = path.with_name("local.yaml.bak_%s" % time.strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, backup)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return backup


def show() -> int:
    """Print the active effective site settings for both feeding and drinking."""
    feeding_config.reload()
    lp = _local_path()
    print(f"State dir : {state_dir()}")
    print(f"local.yaml: {lp} ({'exists' if lp.exists() else 'not created yet'})")
    rows = [
        ("Workspace", [
            ("workspace.user_side", cfg.get("workspace.user_side", None)),
            ("workspace.table_height_m", cfg.get("workspace.table_height_m", None)),
            ("workspace.table_extent_m", cfg.get("workspace.table_extent_m", None)),
            ("workspace.bowl_centre_m", cfg.get("workspace.bowl_centre_m", None)),
            ("workspace.overlook_camera_height_m", cfg.get("workspace.overlook_camera_height_m", None)),
        ]),
        ("Fork & Holder", [
            ("utensil.glass_to_tip_m", cfg.get("utensil.glass_to_tip_m", None)),
            ("utensil.pick.use", cfg.get("utensil.pick.use", None)),
            ("utensil.pick.holder", cfg.get("utensil.pick.holder", None)),
            ("utensil.pick.glass_to_fingertips_m", cfg.get("utensil.pick.glass_to_fingertips_m", None)),
            ("utensil.pick.prompts", cfg.get("utensil.pick.prompts", None)),
            ("utensil.pick.opening_m", cfg.get("utensil.pick.opening_m", None)),
            ("utensil.pick.above_m", cfg.get("utensil.pick.above_m", None)),
            ("utensil.pick.insert_m", cfg.get("utensil.pick.insert_m", None)),
            ("utensil.pick.lift_m", cfg.get("utensil.pick.lift_m", None)),
            ("utensil.pick.look_offset_m", cfg.get("utensil.pick.look_offset_m", None)),
            ("utensil.pick.look_turn_deg", cfg.get("utensil.pick.look_turn_deg", None)),
        ]),
        ("Feeding Delivery", [
            ("delivery.stop_m", cfg.get("delivery.stop_m", None)),
            ("delivery.aim_dz_m", cfg.get("delivery.aim_dz_m", None)),
            ("delivery.pre_approach_wait_s", cfg.get("delivery.pre_approach_wait_s", 0.0)),
            ("delivery.open_mouth_timeout_s", cfg.get("delivery.open_mouth_timeout_s", None)),
            ("delivery.bite_timeout_s", cfg.get("delivery.bite_timeout_s", None)),
            ("delivery.bite_n", cfg.get("delivery.bite_n", None)),
        ]),
        ("Drinking (shared local.yaml)", [
            ("drinking.handle.prompts", cfg.get("drinking.handle.prompts", None)),
            ("drinking.mug.radius_m", cfg.get("drinking.mug.radius_m", None)),
            ("drinking.mug.height_m", cfg.get("drinking.mug.height_m", None)),
            ("drinking.mug.handle_centre_above_bottom_m", cfg.get("drinking.mug.handle_centre_above_bottom_m", None)),
            ("drinking.mug.handle_to_axis_m", cfg.get("drinking.mug.handle_to_axis_m", None)),
            ("drinking.mug.tip_in_tool_m", cfg.get("drinking.mug.tip_in_tool_m", None)),
            ("drinking.grasp.pre_m", cfg.get("drinking.grasp.pre_m", None)),
            ("drinking.grasp.rise_m", cfg.get("drinking.grasp.rise_m", None)),
            ("drinking.grasp.inside_bottom_m", cfg.get("drinking.grasp.inside_bottom_m", None)),
            ("drinking.grasp.inside_top_m", cfg.get("drinking.grasp.inside_top_m", None)),
            ("drinking.grasp.lifted_m", cfg.get("drinking.grasp.lifted_m", None)),
            ("drinking.delivery.wait_open", cfg.get("drinking.delivery.wait_open", None)),
            ("drinking.delivery.pre_approach_wait_s", cfg.get("drinking.delivery.pre_approach_wait_s", None)),
            ("drinking.delivery.stop_m", cfg.get("drinking.delivery.stop_m", None)),
            ("drinking.delivery.aim_dz_m", cfg.get("drinking.delivery.aim_dz_m", None)),
            ("drinking.sip_s", cfg.get("drinking.sip_s", None)),
        ]),
    ]
    for section, items in rows:
        print(f"\n[{section}]")
        for k, v in items:
            print(f"  {k:<44s} = {v!r}")

    # Show captured hover / look / delivery poses (including drink_gaze for cup-handle detection!)
    pose_roles = [
        ("home", "parked start/end pose"),
        ("fork_look", "hover pose over fork holder (SAM3 opening)"),
        ("overlook", "hover pose over bowl (SAM3 bowl + food)"),
        ("deliver", "feeding face-on delivery look (MediaPipe)"),
        ("drink_gaze", "hover pose facing black cup handle (SAM3 hole)"),
        ("drink_hold", "upright carry pose clear of table & user"),
        ("drink_deliver", "drinking face-on delivery look (straw || cam)"),
    ]
    print("\n[Captured Poses (hover / gaze / deliver)]")
    sd = state_dir()
    for name, desc in pose_roles:
        pf = sd / f"{name}.json"
        if pf.exists():
            try:
                j = [round(float(v), 1) for v in json.loads(pf.read_text()).get("joints_deg", [])]
                status = f"CAPTURED {j}"
            except (ValueError, OSError):
                status = "INVALID JSON"
        else:
            status = "not captured yet"
        print(f"  {name:<15s} ({desc:<46s}) : {status}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rammp site", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("show", help="Show active effective feeding + drinking site settings")
    sp = sub.add_parser("set", help="Update one or more site settings in <state_dir>/local.yaml at once")
    sp.add_argument("--user-side", choices=("+y", "-y"))
    sp.add_argument("--table-z", type=float, help="Table top height in arm_mount frame (m)")
    sp.add_argument("--bowl", type=float, nargs=2, metavar=("X", "Y"), help="Approximate bowl centre [x, y] (m)")
    sp.add_argument("--overlook-h", type=float, help="Overlook camera height above table (m)")
    sp.add_argument("--fork-tip", type=float, help="utensil.glass_to_tip_m (m)")
    sp.add_argument("--fork-holder", choices=("top", "side"))
    sp.add_argument("--fork-offset", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                    help="utensil.pick.look_offset_m [dx, dy, dz] (m)")
    sp.add_argument("--fork-turn", type=float, help="utensil.pick.look_turn_deg (deg)")
    sp.add_argument("--fork-above", type=float, help="utensil.pick.above_m (m)")
    sp.add_argument("--fork-insert", type=float, help="utensil.pick.insert_m (m)")
    sp.add_argument("--fork-lift", type=float, help="utensil.pick.lift_m (m)")
    sp.add_argument("--feed-stop", type=float, help="Feeding delivery.stop_m short of mouth (m)")
    sp.add_argument("--feed-dz", type=float, help="Feeding delivery.aim_dz_m vertical offset (m)")
    sp.add_argument("--drink-wait", type=float, help="Drinking wait before approach to mouth (s, default 5.0)")
    sp.add_argument("--drink-sip", type=float, help="Drinking hold time at mouth (s)")
    sp.add_argument("--drink-stop", type=float, help="Drinking delivery.stop_m short of mouth (m)")
    sp.add_argument("--drink-dz", type=float, help="Drinking delivery.aim_dz_m vertical offset (m)")
    sp.add_argument("--drink-wait-open", choices=("true", "false"),
                    help="Gate drinking approach on open mouth (default false: uses standardized wait)")
    sp.add_argument("--drink-rise", type=float, help="drinking.grasp.rise_m hover height above handle pre-grasp (m)")
    sp.add_argument("--cup-prompts", type=str, help="Comma-separated SAM3 prompts for the cup handle")
    sp.add_argument("--set", dest="extra", action="append", default=[], metavar="KEY=YAML",
                    help="Any dotted config key override (repeatable)")
    sp.add_argument("--certify", action="store_true", help="Immediately run offline reachability/clearance check")
    sp.add_argument("--urdf", type=Path, default=None)
    sp.add_argument("--curobo-dir", type=Path, default=None)
    sp.add_argument("--fork-at", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="Fork holder rim [x, y, z] for --certify")
    a = ap.parse_args(argv)

    if a.action == "show":
        return show()

    updates: list[tuple[str, Any]] = []
    if a.user_side is not None:
        updates.append(("workspace.user_side", a.user_side))
    if a.table_z is not None:
        updates.append(("workspace.table_height_m", round(a.table_z, 4)))
    if a.bowl is not None:
        updates.append(("workspace.bowl_centre_m", [round(v, 4) for v in a.bowl]))
    if a.overlook_h is not None:
        updates.append(("workspace.overlook_camera_height_m", round(a.overlook_h, 4)))
    if a.fork_tip is not None:
        updates.append(("utensil.glass_to_tip_m", round(a.fork_tip, 4)))
    if a.fork_holder is not None:
        updates.append(("utensil.pick.holder", a.fork_holder))
    if a.fork_offset is not None:
        updates.append(("utensil.pick.look_offset_m", [round(v, 5) for v in a.fork_offset]))
    if a.fork_turn is not None:
        updates.append(("utensil.pick.look_turn_deg", round(a.fork_turn, 2)))
    if a.fork_above is not None:
        updates.append(("utensil.pick.above_m", round(a.fork_above, 4)))
    if a.fork_insert is not None:
        updates.append(("utensil.pick.insert_m", round(a.fork_insert, 4)))
    if a.fork_lift is not None:
        updates.append(("utensil.pick.lift_m", round(a.fork_lift, 4)))
    if a.feed_stop is not None:
        updates.append(("delivery.stop_m", round(a.feed_stop, 4)))
    if a.feed_dz is not None:
        updates.append(("delivery.aim_dz_m", round(a.feed_dz, 4)))
    if a.drink_wait is not None:
        updates.append(("drinking.delivery.pre_approach_wait_s", round(a.drink_wait, 2)))
    if a.drink_sip is not None:
        updates.append(("drinking.sip_s", round(a.drink_sip, 2)))
    if a.drink_stop is not None:
        updates.append(("drinking.delivery.stop_m", round(a.drink_stop, 4)))
    if a.drink_dz is not None:
        updates.append(("drinking.delivery.aim_dz_m", round(a.drink_dz, 4)))
    if a.drink_wait_open is not None:
        updates.append(("drinking.delivery.wait_open", a.drink_wait_open == "true"))
    if a.drink_rise is not None:
        updates.append(("drinking.grasp.rise_m", round(a.drink_rise, 4)))
    if a.cup_prompts is not None:
        updates.append(("drinking.handle.prompts", [p.strip() for p in a.cup_prompts.split(",") if p.strip()]))
    for item in a.extra:
        k, sep, v = item.partition("=")
        if not sep:
            ap.error("--set expects KEY=VALUE, got %r" % item)
        updates.append((k.strip(), yaml.safe_load(v)))

    if not updates:
        print("Nothing to update (pass at least one option, or use `rammp site show`).")
        return 0

    lp = _local_path()
    data = _load_local(lp)
    for k, v in updates:
        _set_nested(data, k, v)
    backup = _save_local(lp, data)
    feeding_config.reload()
    print(f"Updated {lp}" + (f" (backup -> {backup.name})" if backup else ""))
    for k, v in updates:
        print(f"  {k} = {v!r}")

    if a.certify:
        from rammp_feeding.certify import SiteSpec, WorldCollider, _print_report, certify_site
        from rammp_feeding.kinematics import Chain
        urdf_path = a.urdf or (Path(__file__).resolve().parent.parent / "tests" / "arm_flatbot.urdf")
        kin = Chain(urdf_path.read_text())
        wc = WorldCollider.from_curobo_dir(kin, a.curobo_dir)
        spec = SiteSpec(
            user_side=str(cfg.get("workspace.user_side", "-y") or "-y"),
            table_z=float(cfg.get("workspace.table_height_m", 0.229)),
            bowl_xy=tuple(float(v) for v in (cfg.get("workspace.bowl_centre_m", [0.50, -0.10]) or [0.50, -0.10])),
            glass_to_tip_m=float(cfg.get("utensil.glass_to_tip_m", 0.368)),
            holder_at=tuple(float(v) for v in a.fork_at) if a.fork_at else SiteSpec().holder_at,
            holder_above_m=float(cfg.get("utensil.pick.above_m", 0.04)),
            holder_insert_m=float(cfg.get("utensil.pick.insert_m", 0.0265)),
            holder_lift_m=float(cfg.get("utensil.pick.lift_m", 0.07)),
            delivery_stop_m=float(cfg.get("delivery.stop_m", 0.08)),
        )
        rep = certify_site(kin, wc, spec)
        _print_report(rep)
        return 0 if rep["all_ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
