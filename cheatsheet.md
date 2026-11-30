# rammp-feeding — Operator Cheatsheet

> **Rule #1:** Never run the `rammp` CLI while Sheppy's `feeding` ROS 2 node is running — only one program should command the arm at a time. Keep another terminal ready with `rammp-stop`.
> **Flatbot config (0.7.2):** `utensil.glass_to_tip_m: 0.285` (28.5 cm wrist-camera glass to fork tip after lifting), `delivery.stop_before_mouth_m: 0.08`, optimal single-branch (`J4 < 0`) poses in `tests/poses_flatbot/`.

---

## 1. Emergency Stop & Read-Only Checks (Never Moves the Arm)

```bash
rammp-stop                     # cancel any move in flight safely (arm holds position)
rammp check                    # verify arm, cuRobo, SAM3, cameras, config, poses
rammp state                    # print current joints, tool XYZ, and fork state
rammp find-fork                # READ-ONLY: SAM3 segments fork handle top opening
rammp perceive                 # READ-ONLY: SAM3 segments bowl & food pieces from overlook
rammp site show                # show current config & captured poses
```

---

## 2. Full Feeding Flow — One Command Per Step

Run each step in order, verify the arm, then run the next.

### A. Fork Pick-Up (Black-Box Top Holder)

| # | Command | What it does |
|---|---|---|
| 1 | `rammp pick-fork --stop-after look` | Close tips & move from `home` to `fork_look` over holder |
| 2 | `rammp find-fork` | **READ-ONLY:** SAM3 segments the black rectangular opening + 3D depth |
| 3 | `rammp pick-fork --start-at hover --stop-after hover` | Hover over opening — verify alignment before inserting |
| 4 | `rammp pick-fork --start-at in --stop-after in` | Insert straight down into fork pocket (`26.5 mm`) |
| 5 | `rammp pick-fork --start-at hold --stop-after hold` | Open grooved tips to lock inside fork pocket |
| 6 | `rammp pick-fork --start-at lift` | Lift fork **straight up** out of holder & clear rim |

### B. Bite Loop (Repeat While Food Pieces Remain)

| # | Command | What it does |
|---|---|---|
| 7 | `rammp detect` | Move to `overlook` (food detect pose) & segment bowl/food (`SAM3`) |
| 8 | `rammp perceive` | **READ-ONLY:** Re-check target food piece 3D centroid |
| 9 | `rammp acquire --stop-after over` | Align fork tines above target food piece above rim |
| 10 | `rammp acquire --start-at over --stop-after hover10` | Optional `10 mm` aim check (tweak with `rammp tip DX DY`) |
| 11 | `rammp acquire --start-at over --stop-after plunge` | Plunge straight down to pierce the food piece |
| 12 | `rammp acquire --start-at scoop` | `-90°` scooping turn & lift clear of bowl rim |
| 13 | `rammp deliver --stop-after swing` | Turn toward human face (`deliver` pose) |
| 14 | `rammp deliver --start-at look --stop-after look` | Start MediaPipe open-mouth detector + 3D lip depth |
| 15 | `rammp deliver --start-at approach --stop-after approach` | Approach straight to **`8 cm`** short of open mouth |
| 16 | `rammp deliver --start-at bite --stop-after bite` | Start bite detector & wait until bite is taken |
| 17 | `rammp retract` | Retract straight back & rotate back to `overlook` for next bite |

### C. Bowl Empty → Fork Drop-Off & Home

| # | Command | What it does |
|---|---|---|
| 18 | `rammp put-fork --stop-after back` | Move fork straight over black-box holder |
| 19 | `rammp put-fork --start-at lower --stop-after lower` | Lower fork straight down into holder seat |
| 20 | `rammp put-fork --start-at release --stop-after release` | Close tips to unlock from fork grooves |
| 21 | `rammp put-fork --start-at up` | Rise straight up out of pocket & return `home` |

### Shortcuts
```bash
rammp pick-fork                 # complete fork pick-up in one command
rammp feed --bites 3            # multi-bite meal (returns home when done)
rammp put-fork                  # complete fork drop-off & return home
rammp home                      # return safely to home
```

---

## 3. ROS 2 / Sheppy Interface (`feeding_node`)

Launched by **Sheppy** (`rammp-deployments/december_2026/sheppy-manifest.yaml`) or standalone via `ros2 launch rammp_feeding feeding.launch.py use_orchestrator:=false`.

```bash
# Available action_ids: pick_up_fork | start_meal | feed | finish_meal | put_down_fork
ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'pick_up_fork', params_json: '{}'}" --feedback

ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'start_meal', params_json: '{}'}" --feedback

ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'feed', params_json: '{}'}" --feedback

ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'finish_meal', params_json: '{}'}" --feedback

ros2 action send_goal /feeding/execute_action \
  rammp_orchestrator_interfaces/action/ExecuteAction \
  "{engine_id: 'feeding', action_id: 'put_down_fork', params_json: '{}'}" --feedback
```

### Arbitration Token (Required When Arm Enforces Arbitration Under Sheppy)
```bash
# Before sending ExecuteAction:
ros2 service call /feeding/acquire_control rammp_common_interfaces/srv/AcquireControl \
  "{owner_id: 'feeding', token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"

# After ExecuteAction finishes:
ros2 service call /feeding/release_control rammp_common_interfaces/srv/ReleaseControl \
  "{token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}"
```

### Status & Diagnostics
```bash
ros2 topic echo /feeding/status            # JSON: state, action, registered, mock
ros2 action list | grep feeding
```

---

## 4. Quick Reconfiguration & Pose Capture

```bash
# Inspect feeding config & poses:
rammp site show

# Tune workspace, bowl, fork holder, or delivery stop distance:
rammp site set --table-z 0.229 --bowl 0.50 -0.10 --overlook-h 0.443 --feed-stop 0.08
rammp site set --fork-offset -0.0054 -0.0071 0.0 --fork-insert 0.0265 --fork-lift 0.07

# Re-capture feeding poses:
rammp capture home                    # home pose
rammp capture fork_look               # fork-holder hover pose
rammp capture overlook                # bowl overlook pose
rammp capture deliver                 # feeding delivery pose
```

---

## 5. Offline MuJoCo Digital Twin (with Live OAK-D Pro + Jetson SAM3)

```bash
# Interactive 3D viewer + live wrist-camera HUD (auto-uses http://127.0.0.1:18088 Jetson SAM3 if reachable):
.venv/bin/mjpython sim/flatbot_live.py --mode feeding --speed 1.0

# Record clean 1280x720 demo MP4:
.venv/bin/python sim/record_full_demo.py --mode feeding --out out/sim/flatbot_feeding_demo.mp4
```
