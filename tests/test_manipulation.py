import pytest

from groundtruth.contracts import Clause, Interpretation, available_references
from groundtruth.destinations import Placement
from groundtruth.execution import StrategyRunner
from groundtruth.planning import DeliveryRequest, PhysicalConstraints
from groundtruth.prediction import predict
from groundtruth.semantics import verify_interpretation
from groundtruth.simulation import Simulation
from groundtruth.world import SceneObject, WorkspaceConfig


def verify_delivery(request, config=None):
    sim = Simulation(config or WorkspaceConfig())
    sim.step(120)
    plan = predict(sim.capture(), request)
    print("MANIPULATION", request.destination, plan.status, plan.prediction_ms,
          [(result.strategy.name, result.outcome.reason) for result in plan.candidates], flush=True)
    assert plan.selected
    runner = StrategyRunner(sim, request, plan.selected.strategy)
    for _ in range(10001):
        runner.tick(sim)
        if runner.result is not None:
            break
        sim.step()
    result = runner.result
    print("DELIVERY", result, flush=True)
    assert result.delivered
    assert not result.unintended_contacts and not result.contract_violations
    assert result.final_position == pytest.approx(plan.selected.outcome.final_position, abs=.002)
    return sim, result


def test_real_stack_and_remains_stable_after_retreat():
    request = DeliveryRequest(destination=Placement(kind="on_top", references=("fragile_object",)))
    sim, outcome = verify_delivery(request)
    assert outcome.final_position == pytest.approx((.21, -.23, .16), abs=.007)
    assert outcome.protected_displacement_m["fragile_object"] < .003
    assert sim.world_state().robot.gripping is None
    sim.step(500)
    world = sim.world_state()
    assert world.objects[0].position == pytest.approx(outcome.final_position, abs=.001)
    assert any({c.geom_a, c.geom_b} == {"blue_box", "fragile_object"} for c in world.contacts)


def test_red_box_pickup_and_absolute_position():
    request = DeliveryRequest(target="fragile_object", destination=Placement(kind="position", position=(.41, .10, .06)))
    _, outcome = verify_delivery(request)
    assert outcome.final_position == pytest.approx((.41, .10, .06), abs=.012)


def test_between_and_next_to_authored_geometry():
    cylinder = SceneObject("post", "Cylinder", 0, "cylinder", (.20, .24), (.11, .11, .18))
    walls = (
        SceneObject("left", "Wall 1", 1, "wall", (.00, -.37), (.06, .16, .16)),
        SceneObject("right", "Wall 2", 2, "wall", (.45, -.37), (.06, .16, .16)),
    )
    config = WorkspaceConfig(wall_enabled=False, obstacles=(cylinder, *walls))
    _, between = verify_delivery(
        DeliveryRequest(destination=Placement(kind="between", references=("left", "right"))), config,
    )
    assert between.final_position[:2] == pytest.approx((.225, -.37), abs=.018)
    _, adjacent = verify_delivery(
        DeliveryRequest(destination=Placement(kind="next_to", references=("post",))), config,
    )
    assert .10 < ((adjacent.final_position[0] - .20)**2 + (adjacent.final_position[1] - .24)**2)**.5 < .20


@pytest.mark.parametrize(("placement", "physical_error"), [
    (Placement(kind="on_top", references=("thin",)), "too narrow"),
    (Placement(kind="on_top", references=("tall",)), "release height"),
    (Placement(kind="position", position=(.90, 0)), "workspace"),
    (Placement(kind="position", position=(.30, 0, .30)), "tabletop"),
])
def test_invalid_or_unstable_destinations_are_refused(placement, physical_error):
    config = WorkspaceConfig(wall_enabled=False, obstacles=(
        SceneObject("thin", "Thin", 0, "wall", (.08, .26), (.03, .18, .18)),
        SceneObject("tall", "Tall", 1, "box", (.32, .22), (.14, .14, .45)),
    ))
    sim = Simulation(config)
    sim.step(120)
    plan = predict(sim.capture(), DeliveryRequest(destination=placement))
    assert plan.selected is None
    assert physical_error in plan.explanation


def test_stack_cannot_override_forbidden_contact():
    request = DeliveryRequest(
        destination=Placement(kind="on_top", references=("fragile_object",)),
        constraints=PhysicalConstraints(avoid_contact=("fragile_object",)),
    )
    with pytest.raises(ValueError, match="contract forbids"):
        request.validate_task()


def test_spatial_clause_cannot_swallow_height_restriction():
    sim = Simulation()
    text = "Stack the blue box on the red box and keep maximum height at 17 cm."
    response = Interpretation(clauses=[Clause(kind="deliver", quote=text)])
    contract = verify_interpretation(text, response, available_references(sim.world_state()))
    assert contract.delivery.constraints.max_transport_height_m == .17


@pytest.mark.parametrize("text", [
    "Pon la caja azul encima de la roja.",
    "Mets la boîte bleue sur la rouge.",
])
def test_spatial_normalizer_preserves_target_and_support(text):
    sim = Simulation()
    response = Interpretation(clauses=[Clause(kind="deliver", quote=text)])
    contract = verify_interpretation(text, response, available_references(sim.world_state()))
    assert contract.delivery.target == "blue_box"
    assert contract.delivery.destination == Placement(kind="on_top", references=("fragile_object",))


def test_stack_respects_height_cap():
    sim = Simulation(WorkspaceConfig(wall_enabled=False))
    sim.step(120)
    request = DeliveryRequest(
        destination=Placement(kind="on_top", references=("fragile_object",)),
        constraints=PhysicalConstraints(max_transport_height_m=.17),
    )
    plan = predict(sim.capture(), request)
    assert plan.selected is None
    assert any(candidate.outcome.reason_code == "height_limit" for candidate in plan.candidates)


def test_front_and_behind_are_in_fixed_workspace_frame():
    config = WorkspaceConfig(wall_enabled=False)
    for kind, sign in (("front_of", -1), ("behind", 1)):
        request = DeliveryRequest(destination=Placement(kind=kind, references=("fragile_object",)))
        _, delivered = verify_delivery(request, config)
        assert sign * (delivered.final_position[1] + .23) > .10


def test_live_physics_detects_support_shift_after_release():
    sim = Simulation(WorkspaceConfig(wall_enabled=False))
    sim.step(120)
    request = DeliveryRequest(destination=Placement(kind="on_top", references=("fragile_object",)))
    plan = predict(sim.capture(), request)
    assert plan.selected
    runner = StrategyRunner(sim, request, plan.selected.strategy)
    shifted = False
    for _ in range(8000):
        runner.tick(sim)
        if runner.phase == "retreat" and not shifted:
            sim.data.xfrc_applied[sim.model.body("fragile_object").id, 1] = 4.
            shifted = True
        if runner.result is not None:
            break
        sim.step()
    assert shifted and not runner.result.delivered
    assert runner.result.reason_code in {"unstable_support", "unstable_stack", "protected_displacement", "collision"}
