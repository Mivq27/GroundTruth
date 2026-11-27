import logging
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

import numpy as np

from .execution import Outcome, StrategyRunner
from .prediction import Plan
from .simulation import Simulation, SimulationState
from .world import WorkspaceConfig, WorldState

log = logging.getLogger(__name__)


class ExecutionConflict(ValueError):
    """The workspace or plan does not currently allow the requested operation."""


@dataclass(frozen=True)
class ExecutionStatus:
    plan_id: str
    strategy: str
    state: Literal["running", "completed", "stopped"]
    phase: str
    outcome: Outcome | None = None


class SimulationRuntime:
    """Owns the live simulation on one thread and publishes detached snapshots."""

    def __init__(self, config: WorkspaceConfig):
        self._config = config
        self._commands = Queue(32)
        self._lock = Lock()
        self._halt = Event()
        self._ready = Event()
        self._latest: tuple[WorldState, np.ndarray] | None = None
        self._execution: ExecutionStatus | None = None
        self._runner: StrategyRunner | None = None
        self._revision = 0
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

    def latest(self) -> tuple[WorldState, np.ndarray]:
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

    def planning_source(self, sim: Simulation) -> tuple[int, SimulationState]:
        if self._runner is not None:
            raise ExecutionConflict("Stop the active execution before planning.")
        return self._revision, sim.capture()

    def manual(self, sim: Simulation, operation: Callable[[Simulation], None], interrupt: str | None) -> None:
        if self._runner is not None:
            if interrupt is None:
                raise ExecutionConflict("Stop the active execution before using manual controls.")
            self._runner.finish(sim, "interrupted", interrupt)
            self._publish_execution()
        operation(sim)
        self._revision += 1

    def execute(self, sim: Simulation, plan_id: str, revision: int, plan: Plan) -> None:
        if plan.selected is None:
            raise ExecutionConflict(plan.explanation or "The plan has no validated strategy.")
        if self._runner is not None:
            raise ExecutionConflict("Another plan is already executing.")
        if self._revision != revision or not sim.matches(plan.source):
            raise ExecutionConflict("The workspace changed since planning. Run prediction again.")
        self._runner = StrategyRunner(sim, plan.request, plan.selected.strategy)
        self._revision += 1
        with self._lock:
            self._execution = ExecutionStatus(plan_id, self._runner.strategy.name, "running", self._runner.phase)

    def execution_status(self) -> ExecutionStatus | None:
        with self._lock:
            return self._execution

    def _publish_execution(self) -> None:
        runner, current = self._runner, self._execution
        result, phase = runner.result, runner.phase
        if result is not None:
            state = "completed" if result.delivered else "stopped"
            self._runner = None
        elif phase != current.phase:
            state = "running"
        else:
            return
        with self._lock:
            self._execution = ExecutionStatus(current.plan_id, current.strategy, state, phase, result)

    def _publish(self, sim: Simulation) -> None:
        packet = sim.world_state(), sim.snapshot()
        with self._lock:
            self._latest = packet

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
                    self._runner.tick(sim)
                    self._publish_execution()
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
