import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .contracts import ContractError, PhysicalContract, available_references, compile_contract
from .environment import EnvironmentEdit
from .language import LanguageError, LanguageProvider, OllamaProvider
from .planning import DeliveryRequest
from .prediction import Plan, predict
from .rendering import TARGET_FPS, VideoRenderer
from .runtime import Decision, ExecutionConflict, SimulationRuntime
from .simulation import Simulation
from .world import DEFAULT_WORKSPACE, WorkspaceConfig

STATIC = Path(__file__).with_name("static")
PLAN_HISTORY_SIZE = 16
log = logging.getLogger(__name__)


class Coordinates(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat


class MissionInstruction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    instruction: str = Field(min_length=1, max_length=1000)
    mission_id: str | None = Field(default=None, max_length=32)
    revision: int | None = Field(default=None, ge=1)


class MissionRevision(BaseModel):
    revision: int = Field(ge=1)


@dataclass(frozen=True)
class Mission:
    revision: int
    contract: PhysicalContract
    timeline: tuple[Decision, ...]


@dataclass(frozen=True)
class SavedPlan:
    workspace_revision: int
    plan: Plan
    mission_id: str | None = None
    mission_revision: int | None = None
    timeline: tuple[Decision, ...] = ()


class VideoFeed:
    def __init__(self):
        self.frame: bytes | None = None
        self.changed = asyncio.Event()
        self.clients = 0
        self.status = "idle"

    async def capture(self, runtime: SimulationRuntime) -> None:
        renderer = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                start = loop.time()
                if self.clients:
                    _, snapshot, config = runtime.scene()
                    if renderer is None:
                        renderer = VideoRenderer(config)
                    renderer.set_config(config)
                    self.frame = renderer.jpeg(snapshot)
                    self.status = "streaming"
                    self.changed.set()
                    self.changed = asyncio.Event()
                await asyncio.sleep(max(0, 1 / TARGET_FPS - (loop.time() - start)))
        except Exception:
            self.status = "unavailable"
            self.changed.set()
            log.exception("Frame rendering failed")
        finally:
            if renderer is not None:
                renderer.close()

    async def stream(self) -> AsyncIterator[bytes]:
        self.clients += 1
        try:
            while self.status != "unavailable":
                await self.changed.wait()
                if self.status == "unavailable":
                    break
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + self.frame + b"\r\n"
        finally:
            self.clients -= 1
            if not self.clients and self.status == "streaming":
                self.status = "idle"


def create_app(
    config: WorkspaceConfig = DEFAULT_WORKSPACE,
    language: LanguageProvider | None = None,
) -> FastAPI:
    provider = language if language is not None else OllamaProvider()
    plans: OrderedDict[str, SavedPlan] = OrderedDict()
    missions: OrderedDict[str, Mission] = OrderedDict()
    mission_lock = asyncio.Lock()
    planning = False
    interpreting = False
    editing_id = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        plans.clear()
        missions.clear()
        runtime = SimulationRuntime(config)
        runtime.start()
        video = VideoFeed()
        app.state.runtime = runtime
        app.state.video = video
        capture = asyncio.create_task(video.capture(runtime))
        try:
            yield
        finally:
            capture.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await capture
            finally:
                runtime.close()

    app = FastAPI(title="GroundTruth", version="0.5.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def telemetry():
        runtime = app.state.runtime
        state, _, workspace = runtime.scene()
        execution = runtime.execution_status()
        metrics = runtime.execution_metrics()
        return {
            "simulation": "error" if runtime.error else "running",
            "video": app.state.video.status,
            "world": asdict(state),
            "execution": asdict(execution) if execution else None,
            "environment": asdict(workspace),
            "planning": planning,
            "workspace_revision": runtime.workspace_revision,
            "live_metrics": asdict(metrics) if metrics else None,
        }

    async def run_on_owner[T](operation: Callable[[Simulation], T]) -> T:
        try:
            future = app.state.runtime.submit(operation)
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout=2)
        except ExecutionConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (RuntimeError, TimeoutError) as error:
            raise HTTPException(503, "Simulation command unavailable.") from error

    async def send_command(
        operation: Callable[[Simulation], None], interrupt: str | None = None
    ) -> Response:
        runtime = app.state.runtime
        await run_on_owner(lambda sim: runtime.manual(sim, operation, interrupt))
        return Response(status_code=204)

    def get_plan(plan_id: str) -> SavedPlan:
        if plan_id not in plans:
            raise HTTPException(404, "Plan not found.")
        return plans[plan_id]

    def get_mission(mission_id: str, revision: int) -> Mission:
        mission = missions.get(mission_id)
        if mission is None or mission.revision != revision:
            raise HTTPException(409, "The mission changed or expired. Use its current contract.")
        return mission

    def plan_details(plan_id: str, saved: SavedPlan) -> dict:
        plan = saved.plan
        return {
            "id": plan_id,
            "status": plan.status,
            "explanation": plan.explanation,
            "request": plan.request.model_dump(),
            "selected_index": plan.selected_index,
            "candidate_count": len(plan.candidates),
            "prediction_ms": plan.prediction_ms,
            "workspace_revision": saved.workspace_revision,
            "environment": asdict(plan.source.config),
            "timeline": [asdict(event) for event in saved.timeline],
            "candidates": [asdict(candidate) for candidate in plan.candidates],
        }

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        return telemetry()

    @app.post("/api/robot/move", status_code=204)
    async def move(position: Coordinates):
        return await send_command(lambda sim: sim.robot.move((position.x, position.y, position.z)))

    @app.post("/api/robot/{action}", status_code=204)
    async def robot_action(action: Literal["grasp", "release", "stop"]):
        interrupt = "Emergency stop canceled execution and any pending continuation." if action == "stop" else None
        return await send_command(lambda sim: getattr(sim.robot, action)(), interrupt)

    @app.post("/api/reset", status_code=204)
    async def reset():
        return await send_command(app.state.runtime.reset_workspace, "Workspace reset by the operator.")

    @app.patch("/api/environment", status_code=204)
    async def edit_environment(edit: EnvironmentEdit):
        runtime = app.state.runtime
        await run_on_owner(lambda sim: runtime.edit_environment(sim, edit))
        return Response(status_code=204)

    async def make_plan(
        request: DeliveryRequest, mission_id: str | None = None, mission_revision: int | None = None,
    ):
        nonlocal planning
        try:
            request.validate_task()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if planning:
            raise HTTPException(409, "A prediction is already running.")
        planning = True
        try:
            revision, source = await run_on_owner(app.state.runtime.planning_source)
            plan = await asyncio.to_thread(predict, source, request)
        finally:
            planning = False
        events = ()
        if mission_id is not None:
            events = get_mission(mission_id, mission_revision).timeline
        rejected = sum(not candidate.outcome.delivered for candidate in plan.candidates)
        events += (Decision(None, "planning", f"Evaluated {len(plan.candidates)} futures in {plan.prediction_ms:.0f} ms."),)
        if rejected:
            events += (Decision(None, "rejected", f"Rejected {rejected} futures on physical constraints or feasibility."),)
        if plan.selected is not None:
            events += (Decision(None, "selected", f"Selected {plan.selected.strategy.name}. Awaiting execution authorization."),)
        else:
            events += (Decision(None, "blocked", plan.explanation or "Prediction returned no valid strategy."),)
        plan_id = uuid4().hex
        saved = SavedPlan(revision, plan, mission_id, mission_revision, events)
        plans[plan_id] = saved
        if len(plans) > PLAN_HISTORY_SIZE:
            plans.popitem(last=False)
        return plan_details(plan_id, saved)

    @app.get("/api/language/status")
    async def language_status():
        return await asyncio.to_thread(provider.availability)

    @app.post("/api/missions/interpret")
    async def interpret_mission(body: MissionInstruction):
        nonlocal interpreting, editing_id
        if interpreting:
            raise HTTPException(409, "An interpretation is already running.")
        if (body.mission_id is None) != (body.revision is None):
            raise HTTPException(422, "An edit requires the mission ID and its current revision.")
        previous = get_mission(body.mission_id, body.revision) if body.mission_id is not None else None
        interpreting, editing_id = True, body.mission_id
        runtime = app.state.runtime
        try:
            world, _ = runtime.latest()
            inventory = available_references(world)
            inference = await asyncio.to_thread(
                provider.interpret, body.instruction, inventory, previous.contract if previous else None,
            )
            interpreted = Decision(None, "interpreted", f"Instruction interpreted by {inference.model}.")
            world, _ = runtime.latest()
            try:
                contract = compile_contract(
                    body.instruction, inference.interpretation, available_references(world),
                    previous.contract if previous else None,
                )
            except ContractError as error:
                raise HTTPException(422, {
                    "code": "invalid_contract", "message": str(error),
                    "model": inference.model, "inference_ms": inference.inference_ms,
                }) from error
            async with mission_lock:
                active = runtime.execution_status()
                if previous is not None and active is not None and active.active:
                    raise HTTPException(409, "Stop the active execution before editing the mission.")
                mission_id = body.mission_id or uuid4().hex
                revision = previous.revision + 1 if previous else 1
                timeline = (interpreted, Decision(None, "validated", f"Physical contract revision {revision} validated."))
                missions[mission_id] = Mission(revision, contract, timeline)
                missions.move_to_end(mission_id)
                if len(missions) > PLAN_HISTORY_SIZE:
                    missions.popitem(last=False)
        except LanguageError as error:
            raise HTTPException(error.status, {
                "code": error.code, "message": str(error), "model": provider.model,
                "inference_ms": error.inference_ms,
            }) from error
        finally:
            interpreting, editing_id = False, None
        return {
            "mission_id": mission_id, "revision": revision, "contract": contract.model_dump(),
            "model": inference.model, "inference_ms": inference.inference_ms,
            "timeline": [asdict(event) for event in timeline],
        }

    @app.post("/api/missions/{mission_id}/plans", status_code=201)
    async def plan_mission(mission_id: str, body: MissionRevision):
        mission = get_mission(mission_id, body.revision)
        return await make_plan(mission.contract.delivery, mission_id, body.revision)

    @app.post("/api/plans", status_code=201)
    async def create_plan(request: DeliveryRequest):
        return await make_plan(request)

    @app.get("/api/plans/{plan_id}")
    async def inspect_plan(plan_id: str):
        return plan_details(plan_id, get_plan(plan_id))

    @app.get("/api/plans/{plan_id}/metrics")
    async def plan_metrics(plan_id: str):
        plan = get_plan(plan_id).plan
        return {
            "candidate_count": len(plan.candidates),
            "valid_count": sum(candidate.outcome.delivered for candidate in plan.candidates),
            "prediction_ms": plan.prediction_ms,
            "rollout_ms": [candidate.prediction_ms for candidate in plan.candidates],
        }

    @app.post("/api/plans/{plan_id}/execute", status_code=202)
    async def execute_plan(plan_id: str):
        saved = get_plan(plan_id)
        runtime = app.state.runtime
        async with mission_lock:
            if saved.mission_id is not None:
                if saved.mission_id == editing_id:
                    raise HTTPException(409, "Wait for the mission edit, then run a fresh prediction.")
                get_mission(saved.mission_id, saved.mission_revision)
            await run_on_owner(lambda sim: runtime.execute(sim, plan_id, saved.workspace_revision, saved.plan))
        return {"plan_id": plan_id, "strategy": saved.plan.selected.strategy.name, "status": "accepted"}

    @app.get("/api/execution")
    async def execution_status():
        status = app.state.runtime.execution_status()
        return asdict(status) if status else None

    @app.get("/api/execution/futures")
    async def execution_futures():
        continuation = app.state.runtime.continuation_plan()
        if continuation is None:
            raise HTTPException(404, "No continuation futures are available.")
        plan_id, attempt, plan = continuation
        return {
            "plan_id": plan_id, "attempt": attempt, "selected_index": plan.selected_index,
            "prediction_ms": plan.prediction_ms, "explanation": plan.explanation,
            "environment": asdict(plan.source.config),
            "candidates": [asdict(candidate) for candidate in plan.candidates],
        }

    @app.get("/video.mjpg", include_in_schema=False)
    async def video_stream():
        video = app.state.video
        if video.status == "unavailable":
            raise HTTPException(503, "Video renderer unavailable.")
        return StreamingResponse(
            video.stream(), media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/state")
    async def live_state(socket: WebSocket):
        await socket.accept()
        try:
            while True:
                await socket.send_json(telemetry())
                try:
                    message = await asyncio.wait_for(socket.receive(), timeout=0.1)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    break
        except (WebSocketDisconnect, OSError):
            pass

    return app


app = create_app()
