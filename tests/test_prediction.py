import numpy as np
import pytest

from groundtruth.execution import StrategyRunner
from groundtruth.planning import DeliveryRequest, PhysicalConstraints, candidate_strategies
from groundtruth.prediction import predict
from groundtruth.simulation import Simulation
from groundtruth.world import DEFAULT_WORKSPACE, WorkspaceConfig


def settled(config=DEFAULT_WORKSPACE):
    sim = Simulation(config)
    sim.step(150)
    return sim


def summarize(plan):
    print(f"\n{plan.status}: {len(plan.candidates)} candidates in {plan.prediction_ms:.1f} ms")
    for candidate in plan.candidates:
        outcome = candidate.outcome
        print(
            f"  {candidate.strategy.name}: {outcome.reason_code or 'delivered'}, "
            f"{candidate.prediction_ms:.1f} ms, {outcome.duration_s:.2f} s simulation, "
            f"{outcome.travel_distance_m:.3f} m, {outcome.reason or outcome.final_position}"
        )


def test_snapshot_restores_integration_and_controller_state():
    live = settled()
    live.robot.move((-.3, .09, .2))
    live.robot.grasp()
    live.step(70)
    source = live.capture()
    branch = Simulation()
    branch.restore(source)
    np.testing.assert_array_equal(branch.snapshot(), source.integration)
    assert branch.robot.capture() == source.controller
    for sim in (branch, live):
        sim.step(120)
    assert branch.snapshot() == pytest.approx(live.snapshot(), abs=1e-9)


def test_unobstructed_direct_and_prediction_isolation():
    live = settled(WorkspaceConfig(wall_enabled=False))
    source = live.capture()
    plan = predict(source, DeliveryRequest())
    summarize(plan)
    assert plan.selected.strategy.name == "Direct"
    assert plan.selected.outcome.delivered
    assert len(plan.candidates) == 1
    np.testing.assert_array_equal(live.snapshot(), source.integration)
    assert live.robot.capture() == source.controller


def test_obstacle_alternative_and_execution_agreement():
    live = settled()
    request = DeliveryRequest()
    plan = predict(live.capture(), request)
    summarize(plan)
    direct = plan.candidates[0]
    assert direct.outcome.reason_code == "collision"
    assert any("wall" in pair for pair in direct.outcome.unintended_contacts)
    assert direct.outcome.max_unintended_force_n > 0
    chosen = plan.selected
    assert chosen.strategy.name == "Over obstacles"
    assert live.matches(plan.source)

    runner = StrategyRunner(live, request, chosen.strategy)
    for _ in range(5000):
        runner.tick(live)
        if runner.result:
            break
        live.step()
    assert runner.result.delivered
    assert runner.result.final_position == pytest.approx(chosen.outcome.final_position, abs=.005)
    assert runner.result.duration_s == pytest.approx(chosen.outcome.duration_s, abs=.05)
    assert live.world_state().robot.gripping is None


def test_height_constraint_changes_selection():
    live = settled()
    request = DeliveryRequest(constraints=PhysicalConstraints(
        max_transport_height_m=.17, avoid_contact=("fragile_object",),
        protected_displacement_m={"fragile_object": .005},
    ))
    plan = predict(live.capture(), request)
    summarize(plan)
    assert plan.selected.strategy.name == "+Y side"
    assert plan.selected.outcome.max_transport_height_m <= .17
    assert plan.selected.outcome.protected_displacement_m["fragile_object"] <= .005
    assert any(c.outcome.reason_code == "height_limit" for c in plan.candidates)


def test_all_invalid_does_not_move_live_state():
    live = settled()
    source = live.capture()
    request = DeliveryRequest(constraints=PhysicalConstraints(max_transport_height_m=.03))
    plan = predict(source, request)
    summarize(plan)
    assert plan.status == "no_valid_candidate"
    assert plan.selected is None
    assert plan.explanation
    assert all(c.outcome.reason_code for c in plan.candidates)
    np.testing.assert_array_equal(live.snapshot(), source.integration)


def test_geometry_changes_generated_routes():
    request = DeliveryRequest()
    default = candidate_strategies(settled(), request)
    taller = candidate_strategies(
        settled(WorkspaceConfig(wall_center_xy=(.08, .08), wall_dimensions=(.12, .38, .29))),
        request,
    )
    assert default[1].stages != taller[1].stages
    default_lane = next(strategy for strategy in default if strategy.name == "+Y side")
    changed_lane = next(strategy for strategy in taller if strategy.name == "+Y side")
    assert changed_lane.stages != default_lane.stages


def test_unexpected_motion_stops_execution():
    live = settled()
    request = DeliveryRequest(constraints=PhysicalConstraints(
        protected_displacement_m={"fragile_object": .002},
    ))
    plan = predict(live.capture(), request)
    runner = StrategyRunner(live, request, plan.selected.strategy)
    live.data.xfrc_applied[live.model.body("fragile_object").id, 0] = 5
    for _ in range(100):
        runner.tick(live)
        if runner.result:
            break
        live.step()
    assert runner.result.reason_code == "protected_displacement"
    assert runner.result.protected_displacement_m["fragile_object"] > .002
    assert live.robot.target == pytest.approx(live.data.qpos[live.robot.axis_positions])
    assert not live.matches(plan.source)
