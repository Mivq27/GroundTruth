# GroundTruth Studio

**Predictive intelligence for physical AI.**

GroundTruth turns natural-language instructions into measurable physical constraints, simulates candidate robotic actions before execution, and adapts when the workspace changes.

Built as an individual project at Copenhagen Hack #7 — *The Intelligence Layer*, November 27–28, 2026.

[Watch the hackathon demo on YouTube](https://youtu.be/Y1OLJHHnNWk) · [Technical documentation](docs/TECHNICAL.md)

![GroundTruth Studio showing a predicted robotic delivery](artifacts/groundtruth-identity-predicted-1920.png)

## Why GroundTruth?

Understanding an instruction is not the same as understanding its physical consequences. A geometrically plausible trajectory can violate a height limit, disturb a protected object, or fail to deliver its payload.

GroundTruth separates language interpretation from motion planning and physics validation. The language model does not directly command the robot. Instead, it produces a structured mission that is checked against the current workspace and evaluated through independent MuJoCo simulations.

## Features

- **Natural-language missions:** interpret supported instructions locally with Ollama and Qwen 3, including context-aware revisions and English, Spanish and French extraction.
- **Physical contracts:** express mandatory height, tilt, contact and displacement constraints separately from preferences.
- **Predictive futures:** evaluate direct, overhead, lateral and bounded multi-waypoint strategies using physical rollouts, then select a valid candidate.
- **Adaptive execution:** replan from the current simulated state after supported environment changes; stop if no continuation passes validation.
- **Spatial manipulation:** deliver objects to zones, coordinates, relative locations or supported stacking destinations.
- **Sequential missions:** queue up to five objectives, predicting each later objective from the actual resulting state.
- **Interactive studio:** edit obstacles, inspect trajectories, examine candidate rejections and monitor live telemetry.
- **Local operation:** language inference, planning, physics and rendering run on the user's machine once the model and dependencies are installed.

The hackathon video also shows a later voice-input demonstration. The currently published code supports text input; the voice implementation is not included in this revision.

## Architecture

```mermaid
flowchart TD
    A["Natural-language instruction"] --> B["Ollama / Qwen 3"]
    B --> C["Grounded physical contract"]
    C --> D["Candidate planner / bounded A*"]
    D --> E["Independent MuJoCo rollouts"]
    E --> F{"Valid candidate?"}
    F -->|No| G["Reject / report failure"]
    F -->|Yes| H["Explicit human authorization"]
    H --> I["Execution and monitoring"]
    I --> J{"Supported environment change?"}
    J -->|Yes| K["Capture live state and replan"]
    K --> L{"Valid continuation?"}
    L -->|Yes| I
    L -->|No| G
    J -->|No| M["Complete current objective or continue monitoring"]
```

The simulated robot is an XYZ gantry with a two-jaw gripper. MuJoCo models gravity, friction, contact forces and rigid-body dynamics. A separate simulation state is used for each prediction, so candidate testing does not change the live workspace.

## Quick start (Windows / PowerShell)

Prerequisites: Python 3.13, Git, [Ollama](https://ollama.com/download) and a working OpenGL graphics environment. Node.js is optional for checking frontend syntax.

```powershell
git clone https://github.com/Mivq27/GroundTruth.git
cd GroundTruth
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:1.7b
```

Start Ollama if it is not already running (in a separate terminal, use `ollama serve`). Then run:

```powershell
$env:GROUNDTRUTH_OLLAMA_MODEL = 'qwen3:1.7b'
.\.venv\Scripts\python.exe -m uvicorn groundtruth.app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use a single Uvicorn worker. The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Try a mission

Enter one of these instructions:

| Instruction | Demonstrates |
| --- | --- |
| Move the blue box into the green area. | Basic pick and place |
| Move the blue box into the green area. Never lift it above 17 centimeters. | Physical constraints and alternate routes |
| Put the blue box on top of the red box. | Spatial placement and stacking |
| Move the red box to the green area, then stack the blue box on top of it. | Sequential objectives |

Click **Predict**, review the contract and candidate futures in **Details**, then click **Execute** to authorize a valid plan. Use **Stop** to interrupt motion.

### Dynamic obstacle

Load **C · Dynamic obstacle** under **Details → Demo scenarios**. Predict and execute the mission, then select **Scene → Introduce wall** while the robot is transporting the payload horizontally. The system holds the payload, evaluates continuations and resumes only if one is validated.

![Adaptive replanning demonstration](artifacts/groundtruth-adaptive.png)

### Blocked mission

Load **D · Blocked mission** to see how GroundTruth refuses to execute when no tested strategy satisfies the physical constraints.

![Blocked mission demonstration](artifacts/groundtruth-blocked.png)

### Stacking

![Stacking demonstration](artifacts/groundtruth-identity-stacked-1920.png)

## Testing and observability

GroundTruth reports candidate prediction time, unintended contact pairs, payload height and tilt, protected-object displacement, delivery outcome and adaptive replanning latency. Predicted failures are tracked separately from live execution contacts. Use **Details** and **Trace** to inspect the measurements.

The planner uses bounded search: up to four seconds for a new delivery and 2.5 seconds per adaptive continuation. These are configured budgets, not guaranteed measured response times.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
node --check groundtruth/static/studio.js
```

To enable the opt-in tests that use the real local language model:

```powershell
$env:GROUNDTRUTH_TEST_OLLAMA = '1'
.\.venv\Scripts\python.exe -m pytest -q -s
Remove-Item Env:GROUNDTRUTH_TEST_OLLAMA
```

## Repository structure

```text
groundtruth/
  app.py           API and mission orchestration
  language.py      Local language-model provider
  contracts.py     Physical contracts
  semantics.py     Grounding and verification
  sequences.py     Sequential missions
  planning.py      Candidate generation
  spatial.py       Spatial search
  prediction.py    Isolated physics rollouts
  execution.py     Motion and constraint monitoring
  runtime.py       Live simulation ownership and replanning
  simulation.py    MuJoCo state and dynamics
  robot.py         Robot control adapter
  workspace.xml    Physical workspace model
  static/          Browser interface
tests/             Automated tests
docs/              Detailed technical documentation
artifacts/         Selected demonstration screenshots
```

## Limitations and future work

GroundTruth is an experimental, simulation-only prototype. It is not a certified safety controller and has not been validated on physical robotic hardware.

- The world state is supplied by the simulator, not camera perception or real-world sensors.
- Bounded search can miss feasible trajectories; refusal is not proof of physical impossibility.
- Automatic continuation is restricted to supported scene edits and stable payload holds during transport or lowering.
- Language interpretation and the simulated physics model can both be imperfect.

Future work includes synchronizing a digital twin with sensor data, adding a physical robot adapter, and measuring sim-to-real prediction error before any real-world safety claims.

For the API, controls, contract definitions and implementation details, see [docs/TECHNICAL.md](docs/TECHNICAL.md).
