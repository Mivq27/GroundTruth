# GroundTruth Studio

GroundTruth Studio runs an XYZ gantry and a two-jaw gripper in MuJoCo. The jaws hold the blue box through contact and friction. For autonomous delivery, GroundTruth simulates alternative routes from the current state, rejects those that violate physical constraints, and offers the best valid route for execution.

## Run locally

From the repository root in PowerShell, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m uvicorn groundtruth.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Run one Uvicorn worker so every browser shares the same workspace. The MJPEG stream targets 1280 × 720 at 30 FPS and uses the local MuJoCo OpenGL renderer. An unavailable renderer is reported separately from the physics connection.

## Predict and execute a delivery

With the robot stationary and the jaws open, select **Blue box** and **Green zone**, then click **Run prediction**. Review the measured results and click **Execute selected strategy** to start the monitored delivery. The default workspace supports an overhead route. A **0.17 m** payload-height ceiling makes the planner choose the +Y route around the wall.

**Stop** interrupts autonomous execution and holds the current tool position and jaw command. **Reset** also interrupts execution and restores the whole workspace. Manual commands or meaningful state drift invalidate a saved plan. Run prediction again after changing the workspace.

The planner evaluates up to five geometric candidates, each for at most 20 simulated seconds. It searches direct, overhead and lateral paths with a fixed gripper orientation. A bounded search can exhaust its candidates even when another route exists. Predictions run without video in independent MuJoCo data instances. The same stage controller and monitors run on the live physics thread during execution.

### Predictive API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/plans` | Capture the workspace and evaluate candidates |
| `GET /api/plans/{id}` | Read the selected index, stages, rejections and physical outcome metrics |
| `GET /api/plans/{id}/metrics` | Read measured total and per-candidate prediction times and counts |
| `POST /api/plans/{id}/execute` | Execute the selected candidate if the live state still matches |
| `GET /api/execution` | Read the latest execution phase or final result, also published through telemetry |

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

The height limit measures the top of the payload in world coordinates from lift through release. The tilt limit measures the object's up axis against vertical. Protected displacement is peak center translation from the initial state, with a default 0.01 m cap for non-target movable objects. The planner treats the jaws' grasp contacts and normal tabletop support as intentional. Other robot or payload collisions invalidate the candidate. Route ranking considers only strategies that pass every physical check.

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
```
