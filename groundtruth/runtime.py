import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from math import dist
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

import numpy as np

from .destinations import Placement
from .environment import EnvironmentEdit, prepare_edit
from .execution import Outcome, StrategyRunner
from .planning import DeliveryRequest
from .prediction import CONTINUATION_BUDGET_S, INITIAL_BUDGET_S, Continuation, Plan, predict
from .robot import Vec3
from .simulation import Simulation, SimulationState, vec3
from .world import SceneObject, WorkspaceConfig, WorldState

log = logging.getLogger(__name__)
MAX_REPLANS = 2
HOLD_SETTLE_S = .12
HOLD_LIMIT_S = .40
RESET_SETTLE_S = .08


class ExecutionConflict(ValueError):
    """The workspace or plan does not currently allow the requested operation."""


@dataclass(frozen=True)
class Decision:
    time_s: float | None
    state: str
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class LiveMetrics:
    peak_payload_height_m: float
    unintended_contacts: int
    contract_violations: int


@dataclass(frozen=True)
class RejectedFuture:
    strategy: str
    reason_code: str | None
    reason: str | None
    predicted_contacts: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ExecutionStatus:
    plan_id: str
    strategy: str
    state: Literal["running", "paused", "replanning", "completed", "blocked", "stopped"]
    phase: str
    outcome: Outcome | None = None
    timeline: tuple[Decision, ...] = ()
    replan_attempts: int = 0
    replan_ms: float | None = None
    rejected_futures: tuple[RejectedFuture, ...] = ()
    replan_candidate_count: int = 0
    step: int = 1
    step_count: int = 1
    target: str | None = None
    destination: Literal["destination"] | Placement | None = None
    step_outcomes: tuple[Outcome, ...] = ()
    failure_reason: str | None = None
    step_prediction_ms: float | None = None
    step_candidate_count: int | None = None

    @property
    def active(self) -> bool:
        return self.state in ("running", "paused", "replanning")


class SimulationRuntime:
    """Owns the live simulation on one thread and publishes detached snapshots."""

    def __init__(self, config: WorkspaceConfig):
        self._config = config
        self._commands = Queue(32)
        self._lock = Lock()
        self._halt = Event()
        self._ready = Event()
        self._latest: tuple[WorldState, np.ndarray, WorkspaceConfig] | None = None
        self._execution: ExecutionStatus | None = None
        self._execution_metrics: LiveMetrics | None = None
        self._continuation_plan: tuple[str, int, Plan] | None = None
        self._runner: StrategyRunner | None = None
        self._expected: Outcome | None = None
        self._pause_time: float | None = None
        self._replan: Future[Plan] | None = None
        self._replan_deadline = 0.0
        self._queued: tuple[DeliveryRequest, ...] = ()
        self._next_plan: Future[Plan] | None = None
        self._mission_displacement: dict[str, tuple[Vec3, float]] = {}
        self._predictor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="groundtruth-replan")
        self._revision = 0
        self._settle_until = RESET_SETTLE_S
        self.error: Exception | None = None
        self._thread = Thread(target=self._run, name="groundtruth-physics")

    def start(self) -> None:
        self._thread.start()
        self._ready.wait()
        if self.error is not None:
            raise RuntimeError("Simulation startup failed") from self.error

    def close(self) -> None:
        self._halt.set()
        self._thread.join()
        self._predictor.shutdown(cancel_futures=True)

    def latest(self) -> tuple[WorldState, np.ndarray]:
        world, snapshot, _ = self.scene()
        return world, snapshot

    def scene(self) -> tuple[WorldState, np.ndarray, WorkspaceConfig]:
        with self._lock:
            if self._latest is None:
                raise RuntimeError("Simulation has not started.")
            return self._latest

    def submit[T](self, operation: Callable[[Simulation], T]) -> Future[T]:
        future: Future[T] = Future()
        with self._lock:
            if self._halt.is_set():
                raise RuntimeError("Simulation is unavailable.")
            try:
                self._commands.put_nowait((operation, future))
            except Full as error:
                raise RuntimeError("Simulation command queue is full.") from error
        return future

    def planning_source(self, sim: Simulation) -> tuple[int, SimulationState] | None:
        if self._execution is not None and self._execution.active:
            raise ExecutionConflict("Stop the active execution before planning.")
        if sim.data.time < self._settle_until:
            return None
        return self._revision, sim.capture()

    def manual(self, sim: Simulation, operation: Callable[[Simulation], None], interrupt: str | None) -> None:
        if self._runner is not None:
            if interrupt is None:
                raise ExecutionConflict("Stop the active execution before using manual controls.")
            self._terminate(sim, "stopped", "interrupted", interrupt)
        elif self._next_plan is not None:
            if interrupt is None:
                raise ExecutionConflict("Stop the active sequence before using manual controls.")
            self._finish_queue(sim, "stopped", interrupt)
        operation(sim)
        self._revision += 1

    def reset_workspace(self, sim: Simulation) -> None:
        if sim.config != self._config:
            sim.adopt_workspace(Simulation(self._config))
        else:
            sim.reset()
        self._settle_until = float(sim.data.time) + RESET_SETTLE_S

    def edit_environment(
        self, sim: Simulation, edit: EnvironmentEdit, obstacles: tuple[SceneObject, ...] | None = None,
    ) -> None:
        runner = self._runner
        if self._pause_time is not None or self._next_plan is not None:
            raise ExecutionConflict("Wait for the current replan or use Emergency stop.")
        if runner is not None and runner.request.target == "fragile_object" and edit.red_center_xy is not None:
            raise ExecutionConflict("The red object is the active mission payload.")
        replacement = prepare_edit(sim, edit, obstacles)
        if replacement is None:
            return
        sim.adopt_workspace(replacement)
        self._revision += 1
        if runner is not None:
            runner.rebind(sim)
            sim.robot.stop()
            if runner.phase not in ("transport", "lower") or not sim.robot.jaws_closed:
                self._terminate(sim, "blocked", "unsupported_continuation",
                                f"Environment changed during {runner.phase}. Operator intervention is required.")
            elif self._execution.replan_attempts >= MAX_REPLANS:
                self._terminate(sim, "blocked", "retry_limit", "The mission used both automatic replan attempts.")
            else:
                self._pause_time = float(sim.data.time)
                self._record(sim, "paused", "Environment changed. Holding the payload and braking the tool.")
        self._publish(sim)

    def execute(
        self, sim: Simulation, plan_id: str, revision: int, plan: Plan, queued: tuple[DeliveryRequest, ...] = (),
        mission_displacement: dict[str, float] | None = None,
    ) -> None:
        if plan.selected is None:
            raise ExecutionConflict(plan.explanation or "The plan has no validated strategy.")
        if self._execution is not None and self._execution.active:
            raise ExecutionConflict("Another plan is already executing.")
        if self._revision != revision or not sim.matches(plan.source):
            raise ExecutionConflict("The workspace changed since planning. Run prediction again.")
        self._mission_displacement = {
            name: (vec3(sim.data.geom(name).xpos), limit) for name, limit in (mission_displacement or {}).items()
        }
        self._runner = StrategyRunner(
            sim, plan.request, plan.selected.strategy, mission_displacement=self._mission_displacement,
        )
        self._queued = queued
        self._expected = plan.selected.outcome
        self._revision += 1
        with self._lock:
            self._execution_metrics = LiveMetrics(0, 0, 0)
            self._continuation_plan = None
            self._execution = ExecutionStatus(
                plan_id, self._runner.strategy.name, "running", self._runner.phase,
                timeline=(Decision(float(sim.data.time), "executing", "Execution authorized for the validated plan."),),
                step_count=1 + len(queued), target=plan.request.target, destination=plan.request.destination,
                step_prediction_ms=plan.prediction_ms, step_candidate_count=len(plan.candidates),
            )

    def execution_status(self) -> ExecutionStatus | None:
        with self._lock:
            return self._execution

    def execution_metrics(self) -> LiveMetrics | None:
        with self._lock:
            return self._execution_metrics

    def continuation_plan(self) -> tuple[str, int, Plan] | None:
        with self._lock:
            return self._continuation_plan

    @property
    def workspace_revision(self) -> int:
        return self._revision

    def _record(self, sim: Simulation, state: str, message: str, **updates) -> None:
        current = self._execution
        event = Decision(float(sim.data.time), "executing" if state == "running" else state, message)
        with self._lock:
            self._execution = replace(current, state=state, timeline=(*current.timeline, event), **updates)

    def _terminate(self, sim: Simulation, state: str, code: str, reason: str) -> None:
        runner = self._runner
        if runner.result is None or runner.result.delivered:
            runner.finish(sim, code, reason)
        self._publish_metrics(runner)
        self._record(sim, state, reason, phase=runner.phase, outcome=runner.result, failure_reason=reason)
        if self._replan is not None:
            self._replan.cancel()
        self._replan = self._pause_time = self._runner = None
        self._queued = ()

    def _finish_queue(self, sim: Simulation, state: str, reason: str, **updates) -> None:
        self._next_plan.cancel()
        self._next_plan = None
        self._queued = ()
        sim.robot.stop()
        self._record(sim, state, reason, failure_reason=reason, **updates)

    def _predict_next(self, sim: Simulation, request: DeliveryRequest, result: Outcome) -> None:
        current = self._execution
        self._runner = None
        self._replan_deadline = monotonic() + INITIAL_BUDGET_S + .5
        self._next_plan = self._predictor.submit(
            predict, sim.capture(), request, reserve_zone=self._reserves_zone(request),
            mission_displacement=self._mission_displacement,
        )
        with self._lock:
            self._continuation_plan = None
        self._record(
            sim, "replanning", f"Step {current.step} completed. Predicting step {current.step + 1}.",
            step=current.step + 1, target=request.target, destination=request.destination,
            phase="planning_step", strategy="", outcome=None, step_prediction_ms=None, step_candidate_count=None,
            step_outcomes=(*current.step_outcomes, result), replan_attempts=0, replan_ms=None,
            rejected_futures=(), replan_candidate_count=0,
        )

    def _reserves_zone(self, request: DeliveryRequest) -> bool:
        return request.destination == "destination" and any(
            item.destination == "destination" and item.target != request.target for item in self._queued
        )

    def _tick_next(self, sim: Simulation) -> None:
        if monotonic() > self._replan_deadline:
            self._finish_queue(sim, "blocked", "Step prediction exceeded its time budget.")
            return
        if not self._next_plan.done():
            return
        try:
            plan = self._next_plan.result()
        except Exception:
            log.exception("Step prediction failed")
            self._finish_queue(sim, "blocked", "Step prediction failed.")
            return
        stats = {"step_prediction_ms": plan.prediction_ms, "step_candidate_count": len(plan.candidates)}
        if plan.selected is None or not sim.matches(plan.source):
            reasons = {(item.outcome.reason_code, item.outcome.reason) for item in plan.candidates}
            detail = next(iter(reasons))[1] if len(reasons) == 1 else None
            self._finish_queue(sim, "blocked",
                               detail or plan.explanation or "The workspace changed during step prediction.", **stats)
            return
        self._next_plan = None
        self._runner = StrategyRunner(
            sim, plan.request, plan.selected.strategy, mission_displacement=self._mission_displacement,
        )
        self._expected = plan.selected.outcome
        self._revision += 1
        self._record(
            sim, "running", f"Step {self._execution.step} validated in {plan.prediction_ms:.0f} ms.",
            strategy=self._runner.strategy.name, phase=self._runner.phase, **stats,
        )

    def _tick_execution(self, sim: Simulation) -> None:
        runner, current = self._runner, self._execution
        if self._pause_time is not None:
            self._tick_pause(sim, runner, current)
            return
        runner.tick(sim)
        result, phase = runner.result, runner.phase
        if result is not None:
            if result.delivered and dist(result.final_position, self._expected.final_position) > .02:
                self._terminate(sim, "blocked", "prediction_deviation",
                                "The final payload position differed from the validated prediction by more than 0.02 m.")
            elif result.delivered:
                self._publish_metrics(runner)
                if self._queued:
                    request, *remaining = self._queued
                    self._queued = tuple(remaining)
                    self._predict_next(sim, request, result)
                else:
                    self._record(sim, "completed", "Payload settled in the destination.", phase=phase, outcome=result,
                                 step_outcomes=(*current.step_outcomes, result))
                    self._runner = None
            else:
                self._terminate(sim, "stopped", result.reason_code, result.reason)
        elif phase != current.phase:
            with self._lock:
                self._execution = replace(current, phase=phase)

    def _tick_pause(self, sim: Simulation, runner: StrategyRunner, current: ExecutionStatus) -> None:
        runner.observe_hold(sim)
        if runner.result is not None:
            self._terminate(sim, "blocked", runner.result.reason_code, runner.result.reason)
            return
        if self._replan is None:
            elapsed = float(sim.data.time) - self._pause_time
            if elapsed < HOLD_SETTLE_S:
                return
            tracking_error = dist(sim.data.qpos[sim.robot.axis_positions], sim.robot.target)
            if np.max(np.abs(sim.data.qvel)) > .008 or tracking_error > .001 or runner.no_grip_time > 0:
                if elapsed > HOLD_LIMIT_S:
                    self._terminate(sim, "blocked", "unsettled_hold", "Could not establish a settled bilateral hold.")
                return
            origins = {name: position for name, position, _ in runner.protected.values()}
            duration = float(sim.data.time) - runner.started
            context = Continuation(origins, max(0, runner.time_budget - duration))
            self._replan_deadline = monotonic() + CONTINUATION_BUDGET_S + .5
            self._replan = self._predictor.submit(
                predict, sim.capture(), runner.request, context, reserve_zone=self._reserves_zone(runner.request),
                mission_displacement=self._mission_displacement,
            )
            self._record(sim, "replanning", "Simulating complete held-payload routes with the unchanged contract.",
                         replan_attempts=current.replan_attempts + 1, replan_ms=None,
                         rejected_futures=(), replan_candidate_count=0)
            return
        if monotonic() > self._replan_deadline:
            self._terminate(sim, "blocked", "prediction_timeout", "Continuation prediction exceeded its time budget.")
            return
        if not self._replan.done():
            return
        try:
            plan = self._replan.result()
        except Exception:
            log.exception("Continuation prediction failed")
            self._terminate(sim, "blocked", "prediction_error", "Continuation prediction failed.")
            return
        rejected = tuple(
            RejectedFuture(c.strategy.name, c.outcome.reason_code, c.outcome.reason, c.outcome.unintended_contacts)
            for c in plan.candidates if not c.outcome.delivered
        )
        with self._lock:
            self._continuation_plan = current.plan_id, current.replan_attempts, plan
            self._execution = replace(
                current, replan_ms=plan.prediction_ms, rejected_futures=rejected,
                replan_candidate_count=len(plan.candidates),
            )
        if plan.selected is None:
            self._terminate(sim, "blocked", plan.status, plan.explanation or "No validated continuation.")
        elif not sim.matches(plan.source):
            self._terminate(sim, "blocked", "hold_changed", "The held state changed during the predictive lookahead.")
        elif plan.selected.outcome.duration_s > runner.time_budget - (float(sim.data.time) - runner.started):
            self._terminate(sim, "blocked", "rollout_limit", "The validated continuation exceeds the remaining mission time.")
        else:
            self._expected = plan.selected.outcome
            runner.resume(plan.selected.strategy)
            self._replan = self._pause_time = None
            self._record(sim, "running", f"Validated continuation selected: {runner.strategy.name}.",
                         strategy=runner.strategy.name, phase=runner.phase)

    def _publish(self, sim: Simulation) -> None:
        packet = sim.world_state(), sim.snapshot(), sim.config
        if self._runner is not None:
            self._publish_metrics(self._runner)
        with self._lock:
            self._latest = packet

    def _publish_metrics(self, runner: StrategyRunner) -> None:
        metrics = LiveMetrics(runner.peak_height, len(runner.contacts), len(runner.contract_violations))
        with self._lock:
            self._execution_metrics = metrics

    def _run(self) -> None:
        try:
            sim = Simulation(self._config)
            self._publish(sim)
            self._ready.set()
            deadline = next_publish = monotonic()
            while not self._halt.is_set():
                try:
                    operation, future = self._commands.get_nowait()
                except Empty:
                    pass
                else:
                    if future.set_running_or_notify_cancel():
                        try:
                            result = operation(sim)
                        except ValueError as error:
                            future.set_exception(error)
                        except Exception as error:
                            future.set_exception(RuntimeError("Simulation command failed."))
                            raise RuntimeError("Simulation command failed.") from error
                        else:
                            future.set_result(result)

                if self._runner is not None:
                    self._tick_execution(sim)
                elif self._next_plan is not None:
                    self._tick_next(sim)
                sim.step()
                now = monotonic()
                if now >= next_publish:
                    self._publish(sim)
                    next_publish = now + 1 / 60
                deadline += sim.timestep
                if now - deadline > 0.05:
                    deadline = now
                self._halt.wait(max(0, deadline - monotonic()))
        except Exception as error:
            self.error = error
            log.exception("Physics worker failed")
        finally:
            with self._lock:
                self._halt.set()
                while not self._commands.empty():
                    _, pending = self._commands.get_nowait()
                    if pending.set_running_or_notify_cancel():
                        pending.set_exception(RuntimeError("Simulation stopped."))
            self._ready.set()
