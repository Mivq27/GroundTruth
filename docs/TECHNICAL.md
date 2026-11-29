# GroundTruth Studio — Technical reference

GroundTruth Studio runs an XYZ gantry and a two-jaw gripper in MuJoCo. The jaws hold the blue box through contact and friction. For autonomous delivery, GroundTruth simulates alternative routes from the current state, rejects those that violate physical constraints, and offers the best valid route for execution.

[Back to the project README](../README.md)

This reference documents the published text-input implementation. For fresh installation, follow the [quick start](../README.md#quick-start-windows--powershell).

## Run locally

From the repository root in PowerShell, after installing the dependencies:

```powershell
.\.venv\Scripts\python.exe -m uvicorn groundtruth.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Run one Uvicorn worker so every browser shares the same workspace. The MJPEG stream targets 1280 × 720 at 30 FPS and uses the local MuJoCo OpenGL renderer. An unavailable renderer is reported separately from the physics connection.

## Natural-language missions

Use **then**, **after**, **next**, or **finally** to queue up to five deliveries. For example, enter **Move the red box to the green area, then stack the blue box on top of it.** Name a shared restriction explicitly, such as **For both steps, never lift the payload above 34 centimeters.** Attach a step-specific restriction to its delivery. To revise a sequence, start a new mission with the full instruction.

**Predict** validates the first step. **Execute** authorizes the full queue. After each completed step, GroundTruth predicts the next one from the live workspace. A failed prediction or an emergency stop ends the queue. **Details** shows the queued objectives and their rules.

Start the local Ollama service and make sure `qwen3:1.7b` is installed. GroundTruth connects to `127.0.0.1:11434`. If needed, install the model from a terminal where the Ollama CLI is available with `ollama pull qwen3:1.7b`. To use the larger installed model, set `$env:GROUNDTRUTH_OLLAMA_MODEL = 'qwen3:4b'` before launching Uvicorn.

1. Enter **Move the blue box into the green area.** and click **Predict**.
2. Open **Details** to review the Physical Contract and Predictive Futures. Each route lists its measured prediction time, contacts, height and tilt. Open **Physical measurements** for forces, travel and protected displacement.
3. Click **Execute** to authorize motion. **Stop** interrupts execution or cancels a pending continuation. **Scene → Reset workspace** restores startup geometry and robot state and invalidates previous plans.
4. Enter **Actually, don't lift it above 17 centimeters.** to revise the same mission. The prior objective and other rules carry over. The combined action predicts the new contract.

Use **Trace** on any future to plot positions sampled during its MuJoCo rollout. The solid line is the payload, the dashed line is the tool, and a rejected trace ends at its failed check. The chart uses the obstacle geometry captured for that prediction. The timeline uses backend UTC timestamps. Live telemetry counts unique unintended contact pairs and violated mandatory rule types. Predicted failures stay in the futures panel.

The contract verifier accepts supported English clause forms and grounds references against the live workspace inventory. It validates all instruction text before committing a revision. Distances accept numeric meters, centimeters and millimeters. Tilt accepts degrees. Example rules include **Never touch the red object**, **Limit displacement of the red object to 5 mm**, **Maximum payload tilt is 12 degrees**, **Choose the shortest valid path**, and **Remove the height restriction**.

The two language-selectable policies are stop and notify when no valid route is found, and require a fresh prediction when the workspace changes before execution. Both are on by default. During an authorized delivery, eligible scene edits trigger the bounded adaptation described below. Instructions that request other triggers, timed actions, unsupported physical metrics, or unknown objects produce validation errors. Structured prediction and manual controls are available independently of Ollama.

## Demonstrate adaptation

Studio opens with the mission controls and live workspace in view. Open **Details** for the demo scenarios, predictive futures, contract, telemetry, timeline, and traces. **Trace** opens the trajectory for the selected future.

Right-drag the viewport to orbit, middle-drag to pan, and scroll to zoom. Left-click to select a rendered object. Double-click it or press **F** over the focused viewport to frame it. Press **Home** to restore the perspective camera. The view selector also offers **Top**, **Front**, and **Follow robot**. Camera changes apply to the local shared video feed and leave physics and plans intact.

To edit the scene, choose **Box**, **Wall**, or **Cylinder**, click **Add object**, and click a clear area of the tabletop. Select an added object in the viewport to edit its dimensions or delete it. In **Move**, click a tabletop destination or drag the selected object and release there. The edit is applied on release after collision validation. The editor supports eight added tabletop obstacles per scene. **Reset workspace** restores startup geometry, clears added objects, and invalidates existing plans.

**Environment quick controls** still let you show, hide, move, or resize the built-in wall and nudge the red object. Added scene obstacles participate in the same live MuJoCo contacts and bounded predictions as the original wall.

1. Select **C · Dynamic obstacle** under **Demo scenarios** and click **Load**. This restores the startup scene, removes the wall, and fills the instruction with a height cap and red-object contact restriction.
2. Click **Predict** and **Execute** for the direct strategy.
3. Once the blue box starts traveling horizontally, open **Scene** and click **Introduce wall**. It enables an actual wall at center `(0, 0)` with dimensions `(0.074, 0.38, 0.22)` m. The robot holds the payload while evaluating continuations and takes the +Y detour if validated.
4. Presets **A** and **B** cover normal delivery and a 17 cm height cap. **D · Blocked mission** starts with a 0.92 m-wide wall and a 17 cm ceiling, so prediction refuses execution. To demonstrate a blocked continuation while already holding the payload, use preset C and apply that wider wall through **Environment controls** during transport.

`PATCH /api/environment` accepts `wall: { enabled, center_xy, dimensions }` and/or `red_center_xy: [x,y]`. Distances are in meters. An owner-thread edit validates the tabletop footprint and a clearance margin against collision geometry before committing. An explicit red-object placement sets the free body's new tabletop pose. The replanner preserves live joint and object state, actuator controls and grip.

Automatic continuation supports settled, bilateral payload holds interrupted during transport or lowering. Pickup, grasp, lift, release and unstable holds require operator intervention. Each objective allows two adaptive replan attempts, with a 2.5-second prediction budget per attempt. While paused, live physics and monitors continue to run. Edits during a pending replan require the current attempt to finish or an emergency stop. Passive disturbances still use the safety monitors and can stop execution. The timeline reports the measured replan latency and separates predicted rejections from live contacts. Results apply to this MuJoCo scene and model.

### Mission API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/language/status` | Check whether the configured model is available |
| `POST /api/missions/interpret` | Submit `instruction`; add `mission_id` and `revision` for an edit |
| `POST /api/missions/{mission_id}/plans` | Predict the saved contract with its current `revision` |
| `POST /api/plans/{id}/execute` | Explicitly authorize a valid plan tied to the current contract and workspace |

The mission response contains the grounded contract and measured inference time. The plan response contains separate physics prediction timings. Missions and plan history are stored in memory.

## Predict and execute a delivery

Open **Advanced controls** for structured prediction with the robot stationary and the jaws open. Select **Blue box** and **Green zone**, then click **Predict structured delivery**. Review the measured results and click **Authorize execution**. The default workspace supports an overhead route. A **0.17 m** payload-height ceiling makes the planner choose the +Y route around the wall.

**Stop** interrupts autonomous execution and holds the current tool position and jaw command. **Reset** also interrupts execution and restores the whole workspace. Manual commands or meaningful state drift invalidate a saved plan. Run prediction again after changing the workspace.

The planner starts with up to five direct, overhead, and lateral candidates. If none passes, bounded A* searches a visibility graph of the current inflated obstacle footprints at contract-permitted heights. It tries up to six additional routes, including multi-turn routes and alternate clearances. Each route must pass a complete detached MuJoCo rollout. The total prediction budget is 4 seconds for a new delivery and 2.5 seconds for an automatic continuation. The fixed-orientation gripper and conservative cylinder bounds limit the search. A search that finds no valid route can leave other routes unexplored.

The extraction model accepts English, Spanish, and French. The verifier grounds phrases against current workspace names and aliases, recovers supported clauses from the original wording when needed, and checks mandatory limits before planning. Give vague height requests a value and unit. “Find another route if something gets in the way” applies to the existing bounded replanning behavior during supported obstacle edits. Execution still requires explicit authorization.

### Placement and stacking

- **Put the blue box on top of the red box.** GroundTruth uses the red box's measured top surface. The gripper releases above that surface, retreats vertically, and the monitor checks that the stack stays supported and settles. The jaws hold the payload by friction in MuJoCo.
- **Leave it next to Cylinder 1.** This preserves the previous payload and restrictions. GroundTruth tests nearby tabletop placements around the cylinder.
- **Put it between Wall 2 and Wall 3.** The destination is the tabletop midpoint of the two referenced geometries.
- **Put the red box at x 0.41, y 0.10.** Coordinates are in meters in the workspace frame. An optional Z describes the settled payload center. Front is negative Y and behind is positive Y, independent of the camera.

For structured requests, `destination` accepts the legacy `"destination"` zone or a placement object such as `{"kind":"on_top","references":["fragile_object"]}` or `{"kind":"position","position":[0.41,0.10]}`. Stacking conflicts with a rule forbidding support contact. Narrow, tilted, unreachable, or unstable supports can be rejected before authorization. The planner supports upright box grasps and flat-top supports. Free-space release and recovery of a box already in a stack are outside the supported workflow.

### Predictive API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/plans` | Capture the workspace and evaluate candidates |
| `GET /api/plans/{id}` | Read the selected index, stages, rejections and physical outcome metrics |
| `GET /api/plans/{id}/metrics` | Read measured total and per-candidate prediction times and counts |
| `POST /api/plans/{id}/execute` | Execute the selected candidate if the live state still matches |
| `GET /api/execution` | Read the latest execution phase or final result, also published through telemetry |
| `GET /api/execution/futures` | Inspect the most recent continuation candidates, sampled traces, and selected index |

Example plan request body

```json
{
  "target": "blue_box",
  "destination": "destination",
  "constraints": {
    "avoid_contact": ["fragile_object"],
    "max_tilt_deg": 15,
    "max_transport_height_m": 0.17,
    "protected_displacement_m": {"fragile_object": 0.005},
    "prefer_shorter": true
  }
}
```

The height limit measures the top of the payload in world coordinates from lift through release. “Keep the payload below 17 cm” excludes 17 cm. “Never lift the box above 17 cm” and “maximum payload height is 170 mm” allow equality. The tilt limit measures the object's up axis against vertical. Protected displacement is peak center translation from the initial state, with a default 0.01 m cap for non-target movable objects. The planner treats the jaws' grasp contacts and normal tabletop support as intentional. Other robot or payload collisions invalidate the candidate. Route ranking considers only strategies that pass every physical check.

## Pick up and deliver the blue box manually

Press **Reset**, then enter each target with **Move to target**. Wait for the tool position to settle before issuing the next command. Coordinates are in world meters at the center between the jaws.

| Step | X | Y | Z |
| --- | ---: | ---: | ---: |
| Align the open jaws with the blue box | -0.45 | 0.00 | 0.045 |
| Press **Grasp** and wait for **Grip contact** to show `blue_box` | | | |
| Lift above the wall | -0.45 | 0.00 | 0.34 |
| Travel across the wall | 0.45 | 0.00 | 0.34 |
| Lower over the green zone | 0.45 | 0.00 | 0.10 |
| Press **Release** and let the box settle | | | |

**Stop** cancels the target and holds the tool near its current position while keeping the current jaw command. If a move hits the wall, stop and back away before trying another route. Reset restores the scene and opens the jaws.

## Simulation and interfaces

- `workspace.xml` defines the gantry, five position actuators, two free objects, initial state, lights and fixed camera.
- `robot.py` defines the adapter protocol and Cartesian implementation. Carrying a grasped object uses the same move command as empty travel.
- `simulation.py` owns one model/data pair, supports fixed-step calls and captures full MuJoCo integration state plus the controller target and jaw state.
- `runtime.py` gives the live model a single physics thread. HTTP commands are queued for that owner. The renderer uses a separate model/data pair and reads snapshots.
- `planning.py` generates geometry-derived candidates and defines task constraints. `prediction.py` isolates, times and ranks rollouts. `execution.py` drives and monitors each stage for both prediction and live execution.
- `WorkspaceConfig` controls wall presence, its XY center and full dimensions in meters. Configure it when constructing `Simulation` or passing it to `create_app` in a custom server entry point.
- `GET /api/state` and `WS /ws/state` expose world state. `POST /api/robot/move` accepts JSON with `x`, `y` and `z`. `POST /api/robot/grasp`, `/api/robot/release`, `/api/robot/stop` and `/api/reset` take no body. The video endpoint is `GET /video.mjpg`. Interactive API docs are at `/docs`.

A collision can stall the manual move while the actuator continues applying bounded force. The red object is physically movable and its contacts are observable. Fragility has no damage model.

## Validate

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
node --check groundtruth/static/studio.js
```

Run the full suite with real local inference enabled, including the sequential mission scenarios.

```powershell
$env:GROUNDTRUTH_TEST_OLLAMA = '1'
.\.venv\Scripts\python.exe -m pytest -q -s
Remove-Item Env:GROUNDTRUTH_TEST_OLLAMA
```
