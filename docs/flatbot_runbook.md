# Flatbot Operator Runbook — Step-by-Step Feeding & Drinking

This guide breaks both **feeding** (`rammp`) and **drinking** (`rammp-drink`) into tiny, individually controllable phases, documents where **wrist-camera SAM3 segmentation** runs, and gives the exact command sequence to reconfigure between experiments and verify safely on flatbot (`snorlax`).

---

## 1. Architecture: Shared Site Config & Wrist-Camera Segmentation

Both modules share **one state folder** (`/srv/rammp_feeding/config` on `snorlax`, mounted at `/config`):
- `local.yaml` — all site values for **both** feeding and drinking (table height, user side, fork holder offsets, bowl region, black cup dimensions, SAM3 prompts, delivery offsets, wait times).
- `wrist_mount.json` — wrist OAK-D Pro extrinsics (`camera_in_tool_m`, `rotation_quat_xyzw`, `tool_from_flange_m`, `tip_px`).
- Pose files: `home.json`, `overlook.json`, `deliver.json`, `fork_look.json`, `drink_gaze.json`, `drink_hold.json`, `drink_deliver.json`.

### Where Wrist-Camera Perception & Segmentation Runs (Nothing Removed)
| Task Phase | Command (Read-Only Check) | What the Wrist Camera Segments |
|---|---|---|
| Fork handle top opening | `rammp find-fork` | SAM3 on `utensil.pick.prompts` (`black rectangular opening`, `black rectangle`, `rectangular hole`); computes opening centroid + yaw; uses ruler `opening_m` when depth inside black cavity is empty |
| Bowl + clear cup | `rammp detect` | Moves to `overlook`, runs SAM3 on `perception.bowl_prompts` (`blue plate`, `blue bowl`, `bowl`), refines bowl centre & floor depth |
| Food piece in cup | `rammp perceive` | SAM3 on food prompts inside the bowl mask; picks best piece & computes 3D plunge point |
| Black cup handle window | `rammp-drink find-handle` | SAM3 on `drinking.handle.prompts` (`black handle`, `black cup handle`, `cup handle`, `mug handle`, `black rectangular handle`); fits handle plane from depth and finds the hollow window opening centroid (`handle.opening`) |
| Seated user mouth | `rammp deliver --start-at look --stop-after look` / `rammp-drink sip --start-at look --stop-after look` | MediaPipe face + lips depth in wrist camera (`deliver.observe_mouth`); saves `last_mouth.json` |

### Key Difference Between Feeding and Drinking Delivery
Both skills share the exact same face-on delivery & approach engine (`rammp_feeding/deliver.py`, with the drinking straw rotated `+90°` parallel to the wrist camera so MediaPipe sees the face head-on in both tasks), differing only in stop distance and completion trigger:
- **Feeding**: `delivery.wait_open: true` (MediaPipe open-mouth detection) → `delivery.stop_m: 0.080 m` (**8 cm** short of mouth) → **torque bite detection** (`deliver.bite`) → retract to bowl for next scoop.
- **Drinking**: `drinking.delivery.wait_open: true` (MediaPipe open-mouth detection; optional `--no-wait-open --wait-s 5.0` for timed wait) → `drinking.delivery.stop_m: 0.10 m` (**10 cm** short of mouth) → hold **`5.0 s`** (`drinking.sip_s: 5.0`) to drink → retract to `drink_hold` → put cup back on table & go `home`.

---

## 2. Quick Reconfiguration Between Experiments (`rammp site`)

Whenever you move the fork holder, bowl, cup, or table — or want to tweak offsets/waits — update `/config/local.yaml` **at once** (automatically saves a timestamped `local.yaml.bak_*` backup):

```bash
# Inspect all active feeding + drinking values at once (never moves the arm)
rammp site show

# Example: adjust fork holder fine alignment after moving/checking hover
rammp site set --fork-offset -0.0054 -0.0071 0.0 --fork-insert 0.0265 --fork-lift 0.07

# Example: adjust approximate bowl centre & verified table height
rammp site set --table-z 0.229 --bowl 0.50 -0.10 --overlook-h 0.443

# Example: adjust drinking sip hold duration, mouth stop distance, hover rise, or black-handle SAM3 prompts
rammp site set --drink-sip 5.0 --drink-stop 0.10 --drink-rise 0.085 --drink-dz 0.0
rammp site set --cup-prompts "black handle,black cup handle,cup handle,mug handle"

# Update & immediately run offline reachability/MEBot clearance certification
rammp site set --table-z 0.229 --bowl 0.50 -0.10 --certify \
    --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo
```

### Fixed vs. Tunable Configuration Checklist
**Fix once per robot / CAD hardware** (in [flatbot.yaml](file:///Users/debajyotidasgupta/Projects/emprise/rammp/config/machines/flatbot.yaml)):
- `workspace.user_side: -y` (mirrors scoop turn to `-90°` and second look to `+y`)
- `utensil.glass_to_tip_m: 0.368` (14.5 in picked fork, camera glass to tines along optical axis)
- `utensil.pick.glass_to_fingertips_m: 0.130` (5 1/8 in to closed grooved tips)
- `utensil.pick.opening_m: [0.024, 0.058, 0.0381]` (top holder opening)
- `drinking.mug.*` (from `Cup_Assembly_(1).stp` CAD, straw rotated `+90°` parallel to camera: `radius_m: 0.0445`, `height_m: 0.226`, `handle_centre_above_bottom_m: 0.150`, `handle_to_axis_m: [0.0, -0.0853, 0.0]`, `tip_in_tool_m: [-0.0853, 0.0713, 0.175]`)
- `drinking.grasp.*` (`pre_m: [0.005, 0.0, 0.145]`, `rise_m: 0.085`, `inside_bottom_m: [0.005, 0.0, 0.048]`, `inside_top_m: [0.032, 0.0, 0.048]`, `lifted_m: [0.185, 0.0, 0.048]`)
- `wrist_mount.json` (`rammp calibrate-wrist` after any camera mount or URDF `0.134 m` puck change)

**Quick-tune before / between experiments** (`rammp site set` + re-capture only the moved hover/look pose):
- Fork holder moved → move arm over holder & `rammp capture fork_look`, run `rammp find-fork`, test `--stop-after hover`, tweak `--fork-offset DX DY DZ`.
- Bowl moved → `rammp site set --bowl X Y` (and re-capture `overlook` if table height changed).
- Drink moved → move arm to the **cup-handle hover/gaze pose** & `rammp-drink capture drink_gaze`, run `rammp-drink find-handle` (tweak pre-grasp hover height with `rammp site set --drink-rise`).
- User seated slightly differently → `rammp site set --feed-stop` (`0.08`) / `--drink-stop` (`0.10`) / `--drink-dz` / `--drink-wait`.

---

## 3. Step-by-Step Testing Sequence (One Move Per Command)

Always keep a hand on the e-stop and another terminal ready with `rammp-stop`.

### Stage 0 — Cold Start & Health Check (Zero Motion)
```bash
rammp check             # arm driver, cuRobo planner, SAM3, wrist camera, state files
rammp state             # verify joints, tool XYZ, fork state
rammp site show         # verify table_z, bowl, fork, and drinking offsets
rammp home              # move to safe home pose
```

### Stage 1 — Fork Pick-Up (Black Top Holder + Grooved Tips)
```bash
rammp pick-fork --stop-after look                       # 1. close tips, move to fork_look
rammp find-fork                                         # 2. READ-ONLY: wrist cam SAM3 segments opening + checks reach
rammp pick-fork --start-at hover --stop-after hover     # 3. hover 40 mm over rim — CHECK alignment & ruler height!
# (if off by a few mm: `rammp site set --fork-offset DX DY 0` and re-run hover)
rammp pick-fork --start-at in --stop-after in           # 4. straight down 26.5 mm into pocket
rammp pick-fork --start-at hold --stop-after hold       # 5. open tips to lock into outer grooves (checks wall stop ~0.57)
rammp pick-fork --start-at lift                         # 6. lift 70 mm straight out & go home
```

### Stage 2 — Feeding Cycle (8-Step Flow, One Phase at a Time)
```bash
rammp detect                                            # 1. go to overlook, SAM3 segments bowl & refines centre
rammp perceive                                          # 2. READ-ONLY: SAM3 segments target food piece
rammp acquire --stop-after over                         # 3. align tines over piece above cup rim
rammp acquire --start-at over --stop-after hover10      # 4. aim check 10 mm over food (if off: `rammp tip DX DY`)
rammp acquire --start-at over --stop-after plunge       # 5. plunge straight into food
rammp acquire --start-at scoop                          # 6. late -90 deg scoop & lift clear of cup rim
rammp deliver --stop-after swing                        # 7. turn toward human (drink/feed delivery look)
rammp deliver --start-at look --stop-after look         # 8. READ-ONLY: wait for open mouth & measure 3D mouth
rammp deliver --start-at approach --stop-after approach # 9. move fork straight toward human's mouth (stop_m short)
rammp deliver --start-at bite --stop-after bite         # 10. wait for bite force acquisition
rammp retract                                           # 11. retract back to bowl for next scoop!

# Once individual steps pass, run a full N-bite meal loop (returns home after N bites):
rammp feed --bites 3
```

### Stage 3 — Fork Put-Back
```bash
rammp put-fork --stop-after back                        # 1. move back to lifted pose over holder
rammp put-fork --start-at lower --stop-after lower      # 2. lower straight onto seat
rammp put-fork --start-at release --stop-after release  # 3. close tips to unlock from grooves
rammp put-fork --start-at up                            # 4. rise straight out & go home
```

### Stage 4 — Drinking Cycle (One Command Per Sub-Part)
*(Ensure fork is put back first so the gripper is empty.)*

Run each command, confirm the arm looks right, then run the next:
```bash
rammp-drink check              # 0. READ-ONLY: verify cup measurements, poses, SAM3, wrist camera

rammp-drink detect-drink       # 1. close tips, move to drink_gaze hover, detect handle hole & pick point
rammp-drink pickup-drink       # 2. move to handle, open grippers to lock grooves, lift upright & carry to drink_hold
rammp-drink face-user          # 3. rotate cup upright to drink_deliver (straw parallel to camera, facing user)
rammp-drink detect-mouth       # 4. start MediaPipe open-mouth detection & save 3D mouth depth
rammp-drink approach-drink     # 5. move straw straight toward user (10 cm stop)
rammp-drink sip-wait           # 6. wait 5.0 s at mouth for user to drink
rammp-drink retract-drink      # 7. come back from mouth & rotate back to drink_hold
rammp-drink place-drink        # 8. rotate upright over table & lower cup down onto table
rammp-drink release-drink      # 9. close grippers, back off out of handle & go to home
# (or `rammp-drink putdown-drink` to run steps 8 + 9 in one shot)

# Once verified step by step, run the complete flow in one command:
rammp-drink drink
```

Need even finer single-motion stops during first-time bring-up? Use the stage flags directly:
```bash
rammp-drink pick --start-at above --stop-after pre      # hover in front of handle opening — check alignment
rammp-drink pick --start-at in --stop-after top         # slide closed tips into opening & up into locking notch
rammp-drink pick --start-at hold --stop-after hold      # open tips fully (0.0) to lock into handle grooves
rammp-drink pick --start-at lift --stop-after carry     # lift upright & carry to drink_hold
```

---

## 4. Sim & Wrist-Camera Stream Verification (Offline)

Before moving hardware after a layout change, verify kinematics, CAD clearance, and wrist-camera framing in MuJoCo:

```bash
# 1. Verify wrist-camera segmentation framing at all 4 looks (fork, bowl, black cup handle, delivery)
.venv/bin/python sim/flatbot_rollout.py \
  --ramms-sim out/sim/ramms-sim \
  --curobo-dir ../rammp-deployments/december_2026/config/robots/flatbot/curobo \
  --drink-poses-dir ../rammp-drinking/tests/poses_flatbot \
  --snorlax-dir out/site_backups/snorlax_20261113_1546 \
  --only camera

# 2. Launch live interactive 3D MuJoCo viewer (press '[' / ']' to view live OAK-D Pro wrist camera)
.venv/bin/mjpython sim/flatbot_live.py --mode feeding
.venv/bin/mjpython sim/flatbot_live.py --mode drinking
.venv/bin/mjpython sim/flatbot_live.py --mode fork
```

---

## 5. Emergency Stop & Fine Manual Adjustments
- **Cancel in flight**: run `rammp-stop` from another terminal (arm holds position safely; prefer over hard e-stop).
- **Small checked jogs** (max 0.20 m / 90°, collision-checked): `rammp up 0.02`, `rammp down 0.01`, `rammp move DX DY DZ`, `rammp turn DEG`, `rammp point-down`, `rammp joint J DEG`, `rammp gripper open|close`.
- **Important flatbot hardware check**: Verify `workspace.table_height_m` by wrist depth before the first scoop — offline sweeps show `table_z = 0.229 m` passes 8/8 bowl positions at 22° tilt, whereas `table_z >= 0.245 m` exceeds flatbot's vertical reach with the 14.5 in fork.
