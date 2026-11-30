"""Live OAK-D Pro wrist-camera feed window (RGB + Segmentation overlay + Colorized Depth + 3D target HUD).

Runs in its own process alongside `mjpython sim/flatbot_live.py` (avoiding macOS Cocoa/OpenGL thread conflicts)
and also provides the closed-loop 3D back-projection helper (`perceive_from_wrist_camera`) used by `flatbot_live.py`
to compute grasp / plunge / mouth targets purely from the wrist camera's RGB + metric depth + segmentation mask.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_FACE_LIPS = [0, 13, 14, 17, 37, 61, 78, 84, 267, 291, 308, 314]
_FACE_EYES = (33, 263)
_FACE_DETECTOR = None


def _get_face_detector():
    """Lazy-load production MediaPipe FaceLandmarker (same model as rammp_feeding/face.py)."""
    global _FACE_DETECTOR
    if _FACE_DETECTOR is not None:
        return _FACE_DETECTOR
    model_path = ROOT / "out" / "sim" / "face_landmarker.task"
    if not model_path.exists():
        return None
    try:
        from mediapipe.tasks.python import BaseOptions, vision
        _FACE_DETECTOR = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                num_faces=1,
            )
        )
    except Exception:
        _FACE_DETECTOR = None
    return _FACE_DETECTOR


def detect_face_rgb_depth(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    open_threshold: float = 0.15,
) -> dict:
    """Run real MediaPipe FaceLandmarker + 3D lip depth back-projection on a wrist_camera frame."""
    det = _get_face_detector()
    if det is None:
        return dict(ok=False, reason="mediapipe face_landmarker unavailable")
    import mediapipe as mp
    h, w = rgb.shape[:2]
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return dict(ok=False, reason="no face in wrist camera view")
    L = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], float)
    mar = float(np.linalg.norm(L[13] - L[14]) / max(1e-6, np.linalg.norm(L[61] - L[291])))
    mu, mv = L[[13, 14]].mean(0)
    # 3D lip depth median (exact same 5x5 lip window logic as rammp_feeding/face.py)
    zs = []
    for idx in _FACE_LIPS:
        u_i, v_i = int(round(L[idx, 0])), int(round(L[idx, 1]))
        win = depth_m[max(0, v_i - 2):min(h, v_i + 3), max(0, u_i - 2):min(w, u_i + 3)]
        win = win[np.isfinite(win) & (win > 0.08) & (win < 1.8)]
        if win.size >= 3:
            zs.append(float(np.percentile(win, 20)))
    if not zs:
        return dict(ok=False, mar=mar, is_open=mar > open_threshold, reason="no lip depth")
    z_m = float(np.median(zs))
    fx, fy, cx, cy = camera_intrinsics(m, "wrist_camera", w, h)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    cam_pos = d.cam_xpos[cid].copy()
    R_opt = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    p_cam = np.array([(mu - cx) * z_m / fx, (mv - cy) * z_m / fy, z_m], float)
    mouth_world = cam_pos + R_opt @ p_cam
    return dict(
        ok=True,
        mar=round(mar, 3),
        is_open=bool(mar > open_threshold),
        mouth_xyz=[round(float(v), 4) for v in mouth_world],
        z_depth_m=round(z_m, 4),
        mouth_px=[round(float(mu), 1), round(float(mv), 1)],
        lips_px=L[_FACE_LIPS].round(1).tolist(),
        eyes_px=L[list(_FACE_EYES)].round(1).tolist(),
    )


def detect_face_from_xml(xml_path: Path, qpos: np.ndarray, w: int = 480, h: int = 360) -> dict:
    """One-shot real MediaPipe FaceLandmarker + 3D lip depth detection from wrist_camera."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[: len(qpos)] = qpos
    mujoco.mj_forward(m, d)
    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_rgb = mujoco.Renderer(m, h, w)
    r_dep = mujoco.Renderer(m, h, w)
    r_dep.enable_depth_rendering()
    r_rgb.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    rgb = r_rgb.render().copy()
    r_dep.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    dep = r_dep.render().copy()
    r_rgb.close()
    r_dep.close()
    return detect_face_rgb_depth(m, d, rgb, dep)


def camera_intrinsics(m: mujoco.MjModel, cam_name: str, w: int, h: int) -> tuple[float, float, float, float]:
    """Exact pinhole (fx, fy, cx, cy) matching MuJoCo's camera fovy."""
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy = math.radians(float(m.cam_fovy[cid]))
    fy = 0.5 * h / math.tan(0.5 * fovy)
    return fy, fy, 0.5 * (w - 1), 0.5 * (h - 1)


def backproject_mask(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    cam_name: str,
    depth_m: np.ndarray,
    mask: np.ndarray,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project masked depth pixels into world (arm_mount) 3D points; returns (pts_world (N,3), cam_pos (3,))."""
    h, w = depth_m.shape
    fx, fy, cx, cy = camera_intrinsics(m, cam_name, w, h)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    cam_pos = d.cam_xpos[cid].copy()
    # MuJoCo camera frame: +X right, +Y up, -Z forward.
    # Optical pinhole frame (u right, v down, +Z forward): R_opt = R_mj @ diag(1, -1, -1)
    R_mj = d.cam_xmat[cid].reshape(3, 3)
    R_opt = R_mj @ np.diag([1.0, -1.0, -1.0])

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 3)), cam_pos
    ys, xs = ys[::stride], xs[::stride]
    z = depth_m[ys, xs]
    valid = np.isfinite(z) & (z > 0.05) & (z < 2.0)
    ys, xs, z = ys[valid], xs[valid], z[valid]
    if len(z) == 0:
        return np.zeros((0, 3)), cam_pos
    pts_cam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    pts_world = cam_pos[None, :] + pts_cam @ R_opt.T
    return pts_world, cam_pos


def render_wrist_feeds(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    r_rgb: mujoco.Renderer,
    r_dep: mujoco.Renderer,
    r_seg: mujoco.Renderer,
    wr_opt: mujoco.MjvOption,
    target_prefixes: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render synchronized (rgb, depth_m, target_mask) from OAK-D Pro wrist_camera."""
    r_rgb.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    rgb = r_rgb.render().copy()
    r_dep.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    depth_m = r_dep.render().copy()
    r_seg.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    seg = r_seg.render()

    target_ids = [
        gid for gid in range(m.ngeom)
        if any((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(p) for p in target_prefixes)
    ]
    mask = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], target_ids)
    return rgb, depth_m, mask


def perceive_target_from_xml(
    xml_path: Path,
    qpos: np.ndarray,
    mode: str,
    target_prefixes: tuple[str, ...],
    w: int = 480,
    h: int = 360,
) -> dict:
    """One-shot closed-loop perception using wrist_camera RGB + metric depth + segmentation mask."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[: len(qpos)] = qpos
    mujoco.mj_forward(m, d)

    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_rgb = mujoco.Renderer(m, h, w)
    r_dep = mujoco.Renderer(m, h, w)
    r_dep.enable_depth_rendering()
    r_seg = mujoco.Renderer(m, h, w)
    r_seg.enable_segmentation_rendering()

    _, depth_m, mask = render_wrist_feeds(m, d, r_rgb, r_dep, r_seg, wr_opt, target_prefixes)
    pts, cam_pos = backproject_mask(m, d, "wrist_camera", depth_m, mask, stride=2)
    r_rgb.close()
    r_dep.close()
    r_seg.close()

    if len(pts) < 20:
        return dict(ok=False, n_points=int(len(pts)), cam_pos=cam_pos.tolist())

    # Reject outliers around median (same inlier filter as handle.py / perception.py)
    med = np.median(pts, axis=0)
    pts = pts[np.linalg.norm(pts - med, axis=1) < 0.08]
    if len(pts) < 20:
        return dict(ok=False, n_points=int(len(pts)), cam_pos=cam_pos.tolist())

    # For top fork opening from a tilted look, take midpoint of flat top-rim plane (within 3 mm of z_top -> <0.5 mm err!)
    if mode == "fork":
        z_top = float(np.percentile(pts[:, 2], 98))
        top_pts = pts[pts[:, 2] >= z_top - 0.003]
        if len(top_pts) >= 15:
            cent = np.array([
                0.5 * (top_pts[:, 0].min() + top_pts[:, 0].max()),
                0.5 * (top_pts[:, 1].min() + top_pts[:, 1].max()),
                z_top,
            ])
        else:
            cent = np.median(pts, axis=0)
    else:
        cent = np.median(pts, axis=0)

    out = dict(
        ok=True,
        n_points=int(len(pts)),
        centroid=cent.tolist(),
        bbox_min=pts.min(axis=0).tolist(),
        bbox_max=pts.max(axis=0).tolist(),
        cam_pos=cam_pos.tolist(),
    )
    if mode == "drinking":
        # Run ACTUAL production rammp_drinking.handle.frame_from_points + hollow window opening centroid!
        drink_root = ROOT.parent / "rammp-drinking"
        if str(drink_root) not in sys.path:
            sys.path.insert(0, str(drink_root))
        from rammp_drinking.handle import frame_from_points
        p_h, R_h, size_h = frame_from_points(pts, cam_pos)
        # Ray-plane intersection of the hollow opening inside the handle's convex hull (matching handle.opening())
        m_u8 = mask.astype(np.uint8)
        cs, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            hull = np.zeros_like(m_u8)
            cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
            n_cc, _, stats, cents = cv2.connectedComponentsWithStats(((hull > 0) & (m_u8 == 0)).astype(np.uint8), connectivity=4)
            if n_cc >= 2:
                i_hole = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                if stats[i_hole, cv2.CC_STAT_AREA] >= 150:
                    cu, cv_px = cents[i_hole]
                    fx, fy, cx_p, cy_p = camera_intrinsics(m, "wrist_camera", w, h)
                    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
                    R_opt = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                    ray = R_opt @ np.array([(cu - cx_p) / fx, (cv_px - cy_p) / fy, 1.0])
                    denom = float(ray @ R_h[:, 2])
                    if abs(denom) > 0.2:
                        # Intersect the hollow-hole ray with the handle midplane (~15 mm behind front face)
                        p_mid = p_h - 0.015 * R_h[:, 2]
                        p_hole = cam_pos + ray * float((p_mid - cam_pos) @ R_h[:, 2]) / denom
                        out["opening_p"] = p_hole.tolist()
                        p_h = p_hole
        out["handle_p"] = p_h.tolist()
        out["handle_R"] = R_h.tolist()
        out["handle_size_m"] = size_h
    return out


def sam3_available(sam3_url: str = "http://127.0.0.1:18088") -> bool:
    try:
        with urllib.request.urlopen(f"{sam3_url.rstrip('/')}/health", timeout=1.5) as resp:
            return bool(json.loads(resp.read().decode("utf-8")).get("ok"))
    except Exception:
        return False


def sam3_detect_rgb(
    rgb: np.ndarray,
    prompts: list[str],
    threshold: float = 0.30,
    sam3_url: str = "http://127.0.0.1:18088",
) -> dict:
    """Call the REAL RAMMP SAM3 engine running on Jetson GPU via HTTP bridge."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb), mode="RGB").save(buf, format="PNG")
    payload = json.dumps({
        "rgb_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "prompts": list(prompts),
        "threshold": float(threshold),
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{sam3_url.rstrip('/')}/detect",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    for det in res.get("detections", []):
        m_u8 = np.array(Image.open(io.BytesIO(base64.b64decode(det["mask_png_b64"]))), dtype=np.uint8)
        det["mask"] = m_u8 > 127
    return res


def perceive_sam3_from_xml(
    xml_path: Path,
    qpos: np.ndarray,
    mode: str,
    sam3_url: str = "http://127.0.0.1:18088",
    w: int = 480,
    h: int = 360,
) -> dict:
    """REAL closed-loop SAM3 perception (Jetson GPU) + OAK-D Pro metric depth back-projection."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[: len(qpos)] = qpos
    mujoco.mj_forward(m, d)

    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_rgb = mujoco.Renderer(m, h, w)
    r_dep = mujoco.Renderer(m, h, w)
    r_dep.enable_depth_rendering()
    r_rgb.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    rgb = r_rgb.render().copy()
    r_dep.update_scene(d, camera="wrist_camera", scene_option=wr_opt)
    depth_m = r_dep.render().copy()
    r_rgb.close()
    r_dep.close()

    if mode == "fork":
        prompts = ["black rectangular opening", "rectangular hole", "black rectangle"]
        res = sam3_detect_rgb(rgb, prompts, threshold=0.30, sam3_url=sam3_url)
        best = None
        for det in res.get("detections", []):
            mask = det["mask"]
            area = int(mask.sum())
            if area < 400 or area > 12000:
                continue
            pts_in, cam_pos = backproject_mask(m, d, "wrist_camera", depth_m, mask, stride=1)
            if len(pts_in) < 30:
                continue
            ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > mask.astype(np.uint8)
            ring_pts, _ = backproject_mask(m, d, "wrist_camera", depth_m, ring, stride=1)
            rim_z = float(np.percentile(ring_pts[:, 2], 75)) if len(ring_pts) >= 20 else float(np.median(pts_in[:, 2]))
            if rim_z < 0.25 or rim_z > 0.55:
                continue
            # Use the SAM3 mask's own 3D depth points (midpoint of cavity floor -> eliminates tilt parallax!)
            med = np.median(pts_in, axis=0)
            inliers = pts_in[np.linalg.norm(pts_in - med, axis=1) < 0.05]
            if len(inliers) < 20:
                continue
            c_xy = np.median(inliers[:, :2], axis=0)
            cand = (float(det["score"]), det, [float(c_xy[0]), float(c_xy[1]), rim_z], int(len(inliers)))
            if best is None or cand[0] > best[0]:
                best = cand
        if best is None:
            return dict(ok=False, source="sam3", ms=res.get("ms", 0.0), reason="SAM3 found no fork opening")
        score, det, cent, n_pts = best
        return dict(
            ok=True,
            source="sam3",
            label=det["label"],
            score=round(score, 3),
            ms=res.get("ms", 0.0),
            box=det["box"],
            n_points=n_pts,
            centroid=cent,
        )

    if mode == "feeding":
        bowl_res = sam3_detect_rgb(rgb, ["blue plate", "blue bowl", "bowl"], threshold=0.30, sam3_url=sam3_url)
        bowl_mask = None
        bowl_box = None
        bowl_score = 0.0
        for bdet in bowl_res.get("detections", []):
            if int(bdet["mask"].sum()) >= 1500:
                bm_u8 = bdet["mask"].astype(np.uint8)
                cs, _ = cv2.findContours(bm_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs:
                    hull = np.zeros_like(bm_u8)
                    cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
                    bowl_mask = hull > 0
                else:
                    bowl_mask = bdet["mask"]
                bowl_box = bdet["box"]
                bowl_score = float(bdet["score"])
                break
        food_res = sam3_detect_rgb(rgb, ["strawberry", "piece of food"], threshold=0.45, sam3_url=sam3_url)
        pieces = []
        kept_masks: list[np.ndarray] = []
        for fdet in food_res.get("detections", []):
            fm = fdet["mask"]
            area = int(fm.sum())
            if area < 80 or area > 4000:
                continue
            if bowl_mask is not None:
                overlap = float((fm & bowl_mask).sum()) / max(1, area)
                if overlap < 0.5:
                    continue
            # Deduplicate overlapping prompts ("strawberry" + "piece of food" on same berry)
            dup = False
            for km in kept_masks:
                inter = float((fm & km).sum())
                union = float((fm | km).sum())
                if union > 0 and inter / union > 0.35:
                    dup = True
                    break
            if dup:
                continue
            pts, _ = backproject_mask(m, d, "wrist_camera", depth_m, fm, stride=1)
            if len(pts) < 15:
                continue
            med = np.median(pts, axis=0)
            pts = pts[np.linalg.norm(pts - med, axis=1) < 0.04]
            if len(pts) < 15:
                continue
            kept_masks.append(fm)
            pieces.append(dict(
                label=fdet["label"],
                score=round(float(fdet["score"]), 3),
                box=fdet["box"],
                n_points=int(len(pts)),
                centroid=np.median(pts, axis=0).tolist(),
            ))
        total_ms = round(float(bowl_res.get("ms", 0.0)) + float(food_res.get("ms", 0.0)), 1)
        if not pieces:
            return dict(
                ok=False,
                source="sam3",
                n_pieces=0,
                bowl_score=round(bowl_score, 3),
                bowl_box=bowl_box,
                ms=total_ms,
                pieces=[],
            )
        top = pieces[0]
        return dict(
            ok=True,
            source="sam3",
            n_pieces=len(pieces),
            bowl_score=round(bowl_score, 3),
            bowl_box=bowl_box,
            ms=total_ms,
            label=top["label"],
            score=top["score"],
            box=top["box"],
            n_points=top["n_points"],
            centroid=top["centroid"],
            pieces=pieces,
        )

    if mode == "drinking":
        res = sam3_detect_rgb(
            rgb,
            ["black handle", "black cup handle", "cup handle", "mug handle"],
            threshold=0.30,
            sam3_url=sam3_url,
        )
        for det in res.get("detections", []):
            mask = det["mask"]
            pts, cam_pos = backproject_mask(m, d, "wrist_camera", depth_m, mask, stride=2)
            if len(pts) < 40:
                continue
            med = np.median(pts, axis=0)
            pts = pts[np.linalg.norm(pts - med, axis=1) < 0.08]
            if len(pts) < 40:
                continue
            drink_root = ROOT.parent / "rammp-drinking"
            if str(drink_root) not in sys.path:
                sys.path.insert(0, str(drink_root))
            from rammp_drinking.handle import frame_from_points
            p_h, R_h, size_h = frame_from_points(pts, cam_pos)
            # Cup stands upright on table -> project handle face normal horizontal (eliminates bevel pitch bias)
            n_h = np.array([R_h[0, 2], R_h[1, 2], 0.0], float)
            if np.linalg.norm(n_h) > 1e-3:
                n_h /= np.linalg.norm(n_h)
                x_h = np.array([0.0, 0.0, 1.0])
                R_h = np.stack([x_h, np.cross(n_h, x_h), n_h], axis=1)
            out = dict(
                ok=True,
                source="sam3",
                label=det["label"],
                score=round(float(det["score"]), 3),
                ms=res.get("ms", 0.0),
                box=det["box"],
                n_points=int(len(pts)),
                centroid=np.median(pts, axis=0).tolist(),
                handle_size_m=size_h,
            )
            # Ray-plane intersection of the hollow window opening inside SAM3's handle mask (matching handle.opening())
            m_u8 = mask.astype(np.uint8)
            cs, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                hull = np.zeros_like(m_u8)
                cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
                n_cc, _, stats, cents = cv2.connectedComponentsWithStats(
                    ((hull > 0) & (m_u8 == 0)).astype(np.uint8), connectivity=4
                )
                if n_cc >= 2:
                    i_hole = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    if stats[i_hole, cv2.CC_STAT_AREA] >= 150:
                        cu, cv_px = cents[i_hole]
                        fx, fy, cx_p, cy_p = camera_intrinsics(m, "wrist_camera", w, h)
                        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
                        R_opt = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                        ray = R_opt @ np.array([(cu - cx_p) / fx, (cv_px - cy_p) / fy, 1.0])
                        denom = float(ray @ R_h[:, 2])
                        if abs(denom) > 0.2:
                            # Anchor midplane from median front-face depth along -n (invariant to occluded lower foot!)
                            d_med = float(np.median((pts - cam_pos) @ (-R_h[:, 2])))
                            p_mid = cam_pos - (d_med + 0.016) * R_h[:, 2]
                            p_hole = cam_pos + ray * float((p_mid - cam_pos) @ R_h[:, 2]) / denom
                            out["opening_p"] = p_hole.tolist()
                            p_h = p_hole
            out["handle_p"] = p_h.tolist()
            out["handle_R"] = R_h.tolist()
            return out
        return dict(ok=False, source="sam3", ms=res.get("ms", 0.0), reason="SAM3 found no cup handle")

    return dict(ok=False, source="sam3", reason=f"unknown mode {mode}")


def _draw_hud_panel(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    mode: str,
    phase: str,
    perception_text: str,
    face_info: dict | None = None,
    sam3_dets: list[dict] | None = None,
) -> np.ndarray:
    """Compose side-by-side BGR panel: [Wrist RGB + REAL SAM3/MediaPipe Overlay | Colorized Metric Depth] + status banner."""
    h, w, _ = rgb.shape
    vis = rgb.astype(np.float32)
    n_px = int(mask.sum())
    is_face_phase = (
        any(k in phase.lower() for k in ("deliver", "face", "wait", "mouth", "approach", "sip", "bite", "retract"))
        and "detect_food" not in phase.lower()
        and "over_food" not in phase.lower()
        and "pierce" not in phase.lower()
        and "scoop" not in phase.lower()
        and "overlook" not in phase.lower()
    )
    use_real_sam3 = bool(sam3_dets) and not is_face_phase
    if n_px > 0 and not is_face_phase and not use_real_sam3:
        vis[mask] = 0.58 * vis[mask] + 0.42 * np.array([35.0, 235.0, 140.0])
    bgr = cv2.cvtColor(np.clip(vis, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if use_real_sam3:
        # Scale SAM3 480x360 boxes onto HUD w x h cleanly
        sx, sy = w / 480.0, h / 360.0
        cols = [(40, 240, 90), (30, 220, 255), (255, 175, 45)]
        for i_d, det in enumerate(sam3_dets):
            bx0, by0, bx1, by1 = det["box"]
            x0, y0, x1, y1 = int(bx0 * sx), int(by0 * sy), int(bx1 * sx), int(by1 * sy)
            col = cols[i_d % len(cols)]
            cv2.rectangle(bgr, (x0, y0), (x1, y1), col, 2)
            cx_b, cy_b = (x0 + x1) // 2, (y0 + y1) // 2
            cv2.drawMarker(bgr, (cx_b, cy_b), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(
                bgr, f"SAM3: {det['label']} {det['score']:.2f}",
                (x0, max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA,
            )
    elif n_px > 40 and not is_face_phase:
        ys, xs = np.where(mask)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (120, 245, 60), 2)
        cv2.drawMarker(bgr, (cx, cy), (40, 220, 255), cv2.MARKER_CROSS, 18, 2)
        lbl = "FORK" if "fork" in phase.lower() else ("FOOD" if mode == "feeding" else "HOLDER")
        cv2.putText(bgr, f"{lbl} {n_px}px", (x0, max(18, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 245, 60), 1, cv2.LINE_AA)
        # For drinking, also highlight the segmented HOLLOW HOLE inside the handle (handle.opening()!)
        if mode == "drinking":
            m_u8 = mask.astype(np.uint8)
            cs, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                hull = np.zeros_like(m_u8)
                cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
                hole_mask = (hull > 0) & (m_u8 == 0)
                n_cc, lab, stats, cents = cv2.connectedComponentsWithStats(hole_mask.astype(np.uint8), connectivity=4)
                if n_cc >= 2:
                    i_h = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    if stats[i_h, cv2.CC_STAT_AREA] >= 150:
                        hm = lab == i_h
                        bgr[hm] = (0.55 * bgr[hm] + 0.45 * np.array([30, 230, 255])).astype(np.uint8)
                        hx0, hy0, hw, hh = stats[i_h, :4]
                        hcx, hcy = int(cents[i_h][0]), int(cents[i_h][1])
                        cv2.rectangle(bgr, (hx0, hy0), (hx0 + hw, hy0 + hh), (30, 230, 255), 2)
                        cv2.drawMarker(bgr, (hcx, hcy), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
                        cv2.putText(bgr, f"HOLE ({hcx},{hcy})", (hx0, max(18, hy0 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 230, 255), 2, cv2.LINE_AA)

    # Draw live MediaPipe FaceLandmarker overlay during delivery/wait/mouth phases
    if is_face_phase and face_info and face_info.get("ok"):
        col_f = (30, 235, 255) if face_info["is_open"] else (90, 240, 110)
        for u_e, v_e in face_info.get("eyes_px", []):
            cv2.circle(bgr, (int(u_e), int(v_e)), 4, col_f, -1)
        for u_l, v_l in face_info.get("lips_px", []):
            cv2.circle(bgr, (int(u_l), int(v_l)), 3, col_f, -1)
        mu, mv = int(face_info["mouth_px"][0]), int(face_info["mouth_px"][1])
        cv2.drawMarker(bgr, (mu, mv), col_f, cv2.MARKER_CROSS, 22, 2)
        tag = f"OPEN MOUTH! MAR={face_info['mar']:.2f}" if face_info["is_open"] else f"MOUTH CLOSED MAR={face_info['mar']:.2f}"
        cv2.putText(bgr, tag, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col_f, 2, cv2.LINE_AA)

    # Colorized metric depth (0.15 m .. 1.20 m)
    d_clip = np.clip((depth_m - 0.15) / (1.20 - 0.15), 0.0, 1.0)
    d_u8 = (255.0 * (1.0 - d_clip)).astype(np.uint8)
    d_bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    d_bgr[~np.isfinite(depth_m) | (depth_m > 1.8)] = (20, 22, 28)
    if is_face_phase and face_info and face_info.get("ok"):
        mu, mv = int(face_info["mouth_px"][0]), int(face_info["mouth_px"][1])
        cv2.drawMarker(d_bgr, (mu, mv), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(d_bgr, f"mouth z={face_info['z_depth_m']:.3f}m", (max(8, mu - 55), max(22, mv - 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    elif n_px > 40 and not is_face_phase:
        ys, xs = np.where(mask)
        cx, cy = int(xs.mean()), int(ys.mean())
        d_med = float(np.median(depth_m[mask]))
        cv2.drawMarker(d_bgr, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(d_bgr, f"z={d_med:.3f}m", (max(8, cx - 35), max(20, cy - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(bgr, "OAK-D PRO RGB + SAM3 / MEDIAPIPE", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(d_bgr, "OAK-D PRO METRIC DEPTH (0.15-1.2m)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    body = np.hstack([bgr, d_bgr])
    header = np.full((56, body.shape[1], 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(header, f"FLATBOT LIVE WRIST CAMERA [{mode.upper()}]  |  Phase: {phase}", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(header, perception_text[:115], (12, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 235, 165), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--mode", choices=("feeding", "drinking", "fork"), required=True)
    ap.add_argument("--parent-pid", type=int, default=0)
    args = ap.parse_args()

    prefixes = {
        "feeding": ("food_geom", "cup_", "blue_bowl"),
        "drinking": ("cad_cup_holder_vis",),
        "fork": ("fork_", "holder_"),
    }[args.mode]

    m = mujoco.MjModel.from_xml_path(str(args.xml))
    d = mujoco.MjData(m)
    w, h = 440, 330
    wr_opt = mujoco.MjvOption()
    wr_opt.geomgroup[3] = 0
    r_rgb = mujoco.Renderer(m, h, w)
    r_dep = mujoco.Renderer(m, h, w)
    r_dep.enable_depth_rendering()
    r_seg = mujoco.Renderer(m, h, w)
    r_seg.enable_segmentation_rendering()

    win = f"OAK-D Pro Wrist Camera Feed — {args.mode.upper()}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w * 2, h + 56)

    last_mtime = 0.0
    while True:
        if args.parent_pid > 0:
            try:
                os.kill(args.parent_pid, 0)
            except OSError:
                break
        if args.state.exists():
            try:
                mt = args.state.stat().st_mtime
                if mt != last_mtime:
                    data = np.load(args.state, allow_pickle=False)
                    qpos = data["qpos"]
                    phase = str(data["phase"])
                    ptext = str(data["perception"])
                    sam3_dets = json.loads(str(data["sam3_json"])) if "sam3_json" in data.files else []
                    d.qpos[: len(qpos)] = qpos
                    mujoco.mj_forward(m, d)
                    active_prefixes = ("fork_block_wall_", "fork_opening_dark_vis") if (args.mode == "feeding" and "fork" in phase.lower()) else (
                        ("food_geom_",) if args.mode == "feeding" else prefixes
                    )
                    rgb, dep, mask = render_wrist_feeds(m, d, r_rgb, r_dep, r_seg, wr_opt, active_prefixes)
                    finfo = None
                    if (
                        any(k in phase.lower() for k in ("deliver", "face", "wait", "mouth", "approach", "sip", "bite", "retract"))
                        and "detect_food" not in phase.lower()
                        and "over_food" not in phase.lower()
                        and "pierce" not in phase.lower()
                        and "scoop" not in phase.lower()
                        and "overlook" not in phase.lower()
                    ):
                        finfo = detect_face_rgb_depth(m, d, rgb, dep)
                    panel = _draw_hud_panel(rgb, dep, mask, args.mode, phase, ptext, face_info=finfo, sam3_dets=sam3_dets)
                    cv2.imshow(win, panel)
                    last_mtime = mt
            except Exception:
                pass
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
    cv2.destroyAllWindows()
    r_rgb.close()
    r_dep.close()
    r_seg.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
