from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .destinations import DestinationError, resolve
from .execution import MAX_ROLLOUT_SECONDS, Outcome, StrategyRunner
from .planning import DeliveryRequest, Strategy, candidate_strategies
from .robot import Vec3
from .simulation import Simulation, SimulationState, vec3

CONTINUATION_BUDGET_S = 2.5
INITIAL_BUDGET_S = 4.0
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
    search_ms: float = 0.
    fast_candidate_count: int = 0

    @property
    def selected(self) -> CandidateResult | None:
        return None if self.selected_index is None else self.candidates[self.selected_index]


def evaluate(
    sim: Simulation, request: DeliveryRequest, strategy: Strategy,
    continuation: Continuation | None = None, deadline: float | None = None, *,
    mission_displacement: dict[str, tuple[Vec3, float]] | None = None,
) -> CandidateResult:
    start = perf_counter()
    budget = MAX_ROLLOUT_SECONDS if continuation is None else continuation.remaining_s
    origins = None if continuation is None else continuation.protected_origins
    runner = StrategyRunner(sim, request, strategy, protected_origins=origins, time_budget=budget,
                            mission_displacement=mission_displacement)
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
    source: SimulationState, request: DeliveryRequest, continuation: Continuation | None = None, *,
    fast_only: bool = False, reserve_zone: bool = False,
    mission_displacement: dict[str, tuple[Vec3, float]] | None = None,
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
    deadline = start + (CONTINUATION_BUDGET_S if continuing else INITIAL_BUDGET_S)
    search_start = perf_counter()
    try:
        names = {"blue_box", "fragile_object", "wall", *(item.id for item in source.config.obstacles)}
        if set(request.constraints.avoid_contact) - names:
            raise DestinationError("A named obstacle is no longer in the scene. Review the contact restriction.")
        goals = resolve(branch, request.target, request.destination, reserve_zone=reserve_zone)
        fast = candidate_strategies(branch, request, continuing=continuing, destination=goals[0])
    except DestinationError as error:
        return Plan(source, request, (), None, "invalid_destination", str(error), (perf_counter() - start) * 1000)
    search_ms = (perf_counter() - search_start) * 1000

    def rollouts(strategies, *, stop_on_success=False):
        for strategy in strategies:
            if perf_counter() >= deadline:
                break
            branch.restore(source)
            result = evaluate(branch, request, strategy, continuation, deadline,
                              mission_displacement=mission_displacement)
            candidates.append(result)
            if result.outcome.reason_code == "prediction_timeout" or (stop_on_success and result.outcome.delivered):
                break

    rollouts(fast)
    fast_count = len(candidates)
    if not fast_only and not any(item.outcome.delivered for item in candidates) and perf_counter() < deadline:
        branch.restore(source)
        search_start = perf_counter()
        generalized = candidate_strategies(
            branch, request, continuing=continuing, generalized=True, destination=goals[0],
        )
        alternatives = ()
        for index, goal in enumerate(goals[1:], 2):
            variants = candidate_strategies(branch, request, continuing=continuing, destination=goal)
            alternatives += tuple(replace(item, name=f"{item.name} · placement {index}")
                                  for item in (variants[:2] if request.destination == "destination" else variants))
        alternatives = alternatives + generalized if request.destination == "destination" else generalized + alternatives
        search_ms += (perf_counter() - search_start) * 1000
        rollouts(alternatives[:8], stop_on_success=True)

    valid = [(index, result.outcome) for index, result in enumerate(candidates) if result.outcome.delivered]
    if request.constraints.prefer_shorter:
        key = lambda entry: (entry[1].travel_distance_m, entry[1].duration_s, entry[1].max_tilt_deg)
    else:
        key = lambda entry: (entry[1].duration_s, entry[1].max_tilt_deg, entry[1].travel_distance_m)
    selected = min(valid, key=key)[0] if valid else None
    timed_out = perf_counter() >= deadline
    status = "ready" if valid else "search_budget_exhausted" if timed_out else "no_valid_candidate"
    explanation = None
    if not valid:
        explanation = ("Planning ran out of time. Try a simpler layout or run prediction again." if timed_out
                       else "No valid route found. Try moving an obstacle or changing the mission.")
    return Plan(source, request, tuple(candidates), selected, status, explanation,
                (perf_counter() - start) * 1000, search_ms, fast_count)
