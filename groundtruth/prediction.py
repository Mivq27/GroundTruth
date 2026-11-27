from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .execution import MAX_ROLLOUT_SECONDS, Outcome, StrategyRunner
from .planning import DeliveryRequest, Strategy, candidate_strategies
from .robot import Vec3
from .simulation import Simulation, SimulationState, vec3

CONTINUATION_BUDGET_S = 2.5
TRACE_INTERVAL_STEPS = 35


@dataclass(frozen=True)
class Continuation:
    protected_origins: dict[str, Vec3]
    remaining_s: float


@dataclass(frozen=True)
class TrajectorySample:
    time_s: float
    tool: Vec3
    payload: Vec3


@dataclass(frozen=True)
class CandidateResult:
    strategy: Strategy
    outcome: Outcome
    prediction_ms: float
    trajectory: tuple[TrajectorySample, ...]


@dataclass(frozen=True)
class Plan:
    source: SimulationState
    request: DeliveryRequest
    candidates: tuple[CandidateResult, ...]
    selected_index: int | None
    status: str
    explanation: str | None
    prediction_ms: float

    @property
    def selected(self) -> CandidateResult | None:
        return None if self.selected_index is None else self.candidates[self.selected_index]


def evaluate(
    sim: Simulation, request: DeliveryRequest, strategy: Strategy,
    continuation: Continuation | None = None, deadline: float | None = None,
) -> CandidateResult:
    start = perf_counter()
    budget = MAX_ROLLOUT_SECONDS if continuation is None else continuation.remaining_s
    origins = None if continuation is None else continuation.protected_origins
    runner = StrategyRunner(sim, request, strategy, protected_origins=origins, time_budget=budget)
    samples = []

    def sample() -> None:
        samples.append(TrajectorySample(
            float(sim.data.time) - runner.started,
            vec3(sim.data.qpos[sim.robot.axis_positions]),
            vec3(sim.data.geom_xpos[runner.payload]),
        ))

    for step in range(round(budget / sim.timestep) + 1):
        if step % TRACE_INTERVAL_STEPS == 0:
            sample()
        if deadline is not None and step % 32 == 0 and perf_counter() >= deadline:
            runner.finish(sim, "prediction_timeout", "The continuation prediction time budget expired.")
            break
        runner.tick(sim)
        if runner.result is not None:
            break
        sim.step()
    else:
        runner.finish(sim, "rollout_limit", "The strategy exceeded the physics rollout time limit.")
    if samples[-1].time_s < float(sim.data.time) - runner.started:
        sample()
    return CandidateResult(strategy, runner.result, (perf_counter() - start) * 1000, tuple(samples))


def predict(
    source: SimulationState, request: DeliveryRequest, continuation: Continuation | None = None,
) -> Plan:
    request.validate_task()
    start = perf_counter()
    branch = Simulation(source.config)
    branch.restore(source)

    continuing = continuation is not None
    if (source.controller.jaws_closed != continuing or np.max(np.abs(source.qvel)) > .025
            or np.max(np.abs(source.qpos[branch.robot.axis_positions] - source.controller.target)) > .003):
        return Plan(
            source, request, (), None, "workspace_busy",
            "Continuation requires a settled, closed gripper." if continuing
            else "Stop the robot and open the jaws before capturing a new plan.",
            (perf_counter() - start) * 1000,
        )
    if continuing and branch.world_state().robot.gripping != request.target:
        return Plan(source, request, (), None, "unsupported_continuation",
                    "A loaded bilateral grip is required for continuation.", (perf_counter() - start) * 1000)

    candidates = []
    deadline = start + CONTINUATION_BUDGET_S if continuing else None
    for strategy in candidate_strategies(branch, request, continuing=continuing):
        branch = Simulation(source.config)
        branch.restore(source)
        result = evaluate(branch, request, strategy, continuation, deadline)
        candidates.append(result)
        if result.outcome.reason_code == "prediction_timeout":
            break

    valid = [(index, result.outcome) for index, result in enumerate(candidates) if result.outcome.delivered]
    if request.constraints.prefer_shorter:
        key = lambda entry: (entry[1].travel_distance_m, entry[1].duration_s, entry[1].max_tilt_deg)
    else:
        key = lambda entry: (entry[1].duration_s, entry[1].max_tilt_deg, entry[1].travel_distance_m)
    selected = min(valid, key=key)[0] if valid else None
    status = "ready" if selected is not None else "no_valid_candidate"
    explanation = None if valid else "All generated strategies were rejected. The search covered a bounded set of routes."
    return Plan(source, request, tuple(candidates), selected, status, explanation, (perf_counter() - start) * 1000)
