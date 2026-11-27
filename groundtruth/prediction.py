from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .execution import MAX_ROLLOUT_SECONDS, Outcome, StrategyRunner
from .planning import DeliveryRequest, Strategy, candidate_strategies
from .simulation import Simulation, SimulationState


@dataclass(frozen=True)
class CandidateResult:
    strategy: Strategy
    outcome: Outcome
    prediction_ms: float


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


def evaluate(sim: Simulation, request: DeliveryRequest, strategy: Strategy) -> CandidateResult:
    start = perf_counter()
    runner = StrategyRunner(sim, request, strategy)
    for _ in range(round(MAX_ROLLOUT_SECONDS / sim.timestep) + 1):
        runner.tick(sim)
        if runner.result is not None:
            break
        sim.step()
    else:
        runner.finish(sim, "rollout_limit", "The strategy exceeded the physics rollout time limit.")
    return CandidateResult(strategy, runner.result, (perf_counter() - start) * 1000)


def predict(source: SimulationState, request: DeliveryRequest) -> Plan:
    request.validate_task()
    start = perf_counter()
    branch = Simulation(source.config)
    branch.restore(source)

    if (source.controller.jaws_closed or np.max(np.abs(source.qvel)) > .025
            or np.max(np.abs(source.qpos[branch.robot.axis_positions] - source.controller.target)) > .003):
        return Plan(
            source, request, (), None, "workspace_busy",
            "Stop the robot and open the jaws before capturing a new plan.",
            (perf_counter() - start) * 1000,
        )

    candidates = []
    for strategy in candidate_strategies(branch, request):
        branch = Simulation(source.config)
        branch.restore(source)
        candidates.append(evaluate(branch, request, strategy))

    valid = [(index, result.outcome) for index, result in enumerate(candidates) if result.outcome.delivered]
    if request.constraints.prefer_shorter:
        key = lambda entry: (entry[1].travel_distance_m, entry[1].duration_s, entry[1].max_tilt_deg)
    else:
        key = lambda entry: (entry[1].duration_s, entry[1].max_tilt_deg, entry[1].travel_distance_m)
    selected = min(valid, key=key)[0] if valid else None
    status = "ready" if selected is not None else "no_valid_candidate"
    explanation = None if valid else "All generated strategies were rejected. The search covered a bounded set of routes."
    return Plan(source, request, tuple(candidates), selected, status, explanation, (perf_counter() - start) * 1000)
