import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, FiniteFloat

from .planning import DeliveryRequest
from .prediction import Plan, predict
from .rendering import TARGET_FPS, VideoRenderer
from .runtime import ExecutionConflict, SimulationRuntime
from .simulation import Simulation
from .world import DEFAULT_WORKSPACE, WorkspaceConfig

STATIC = Path(__file__).with_name("static")
PLAN_HISTORY_SIZE = 16
log = logging.getLogger(__name__)


class Coordinates(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat


class VideoFeed:
    def __init__(self):
        self.frame: bytes | None = None
        self.changed = asyncio.Event()
        self.clients = 0
        self.status = "idle"

    async def capture(self, config: WorkspaceConfig, runtime: SimulationRuntime) -> None:
        renderer = None
        loop = asyncio.get_running_loop()
        try:
            while True:
                start = loop.time()
                if self.clients:
                    if renderer is None:
                        renderer = VideoRenderer(config)
                    _, snapshot = runtime.latest()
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


def create_app(config: WorkspaceConfig = DEFAULT_WORKSPACE) -> FastAPI:
    plans: OrderedDict[str, tuple[int, Plan]] = OrderedDict()
    planning = False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        plans.clear()
        runtime = SimulationRuntime(config)
        runtime.start()
        video = VideoFeed()
        app.state.runtime = runtime
        app.state.video = video
        capture = asyncio.create_task(video.capture(config, runtime))
        try:
            yield
        finally:
            capture.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await capture
            finally:
                runtime.close()

    app = FastAPI(title="GroundTruth", version="0.2.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def telemetry():
        runtime = app.state.runtime
        state, _ = runtime.latest()
        execution = runtime.execution_status()
        return {
            "simulation": "error" if runtime.error else "running",
            "video": app.state.video.status,
            "world": asdict(state),
            "execution": asdict(execution) if execution else None,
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

    def get_plan(plan_id: str) -> tuple[int, Plan]:
        if plan_id not in plans:
            raise HTTPException(404, "Plan not found.")
        return plans[plan_id]

    def plan_details(plan_id: str, plan: Plan) -> dict:
        return {
            "id": plan_id,
            "status": plan.status,
            "explanation": plan.explanation,
            "request": plan.request.model_dump(),
            "selected_index": plan.selected_index,
            "candidate_count": len(plan.candidates),
            "prediction_ms": plan.prediction_ms,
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
        interrupt = "Execution stopped by the operator." if action == "stop" else None
        return await send_command(lambda sim: getattr(sim.robot, action)(), interrupt)

    @app.post("/api/reset", status_code=204)
    async def reset():
        return await send_command(lambda sim: sim.reset(), "Workspace reset by the operator.")

    @app.post("/api/plans", status_code=201)
    async def create_plan(request: DeliveryRequest):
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
        plan_id = uuid4().hex
        plans[plan_id] = revision, plan
        if len(plans) > PLAN_HISTORY_SIZE:
            plans.popitem(last=False)
        return plan_details(plan_id, plan)

    @app.get("/api/plans/{plan_id}")
    async def inspect_plan(plan_id: str):
        _, plan = get_plan(plan_id)
        return plan_details(plan_id, plan)

    @app.get("/api/plans/{plan_id}/metrics")
    async def plan_metrics(plan_id: str):
        _, plan = get_plan(plan_id)
        return {
            "candidate_count": len(plan.candidates),
            "valid_count": sum(candidate.outcome.delivered for candidate in plan.candidates),
            "prediction_ms": plan.prediction_ms,
            "rollout_ms": [candidate.prediction_ms for candidate in plan.candidates],
        }

    @app.post("/api/plans/{plan_id}/execute", status_code=202)
    async def execute_plan(plan_id: str):
        revision, plan = get_plan(plan_id)
        runtime = app.state.runtime
        await run_on_owner(lambda sim: runtime.execute(sim, plan_id, revision, plan))
        return {"plan_id": plan_id, "strategy": plan.selected.strategy.name, "status": "accepted"}

    @app.get("/api/execution")
    async def execution_status():
        status = app.state.runtime.execution_status()
        return asdict(status) if status else None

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
