import pytest

from groundtruth.execution import StrategyRunner
from groundtruth.planning import DeliveryRequest, PhysicalConstraints
from groundtruth.prediction import Continuation, predict
from groundtruth.simulation import Simulation
from groundtruth.world import SceneObject, WorkspaceConfig


def maze(mixed=False, count=3):
    obstacles = [
        SceneObject("slat_a", "Wall A", 0, "wall", (-.26, .22), (.057, .49, .22)),
        SceneObject("slat_b", "Wall B", 1, "box" if mixed else "wall", (0, -.22), (.057, .49, .22)),
        SceneObject("slat_c", "Wall C", 2, "wall", (.25, .22), (.057, .49, .22)),
    ][:count]
    if mixed:
        obstacles.append(SceneObject("post", "Cylinder", 3, "cylinder", (-.50, .31), (.11, .11, .24)))
    return WorkspaceConfig(wall_enabled=False, obstacles=tuple(obstacles))


def execute(sim, request, plan, origins=None):
    runner = StrategyRunner(sim, request, plan.selected.strategy, protected_origins=origins)
    for _ in range(10001):
        runner.tick(sim)
        if runner.result is not None:
            return runner.result
        sim.step()
    pytest.fail("Execution timed out")


@pytest.mark.parametrize("mixed", [False, True])
def test_staggered_obstacles(mixed):
    sim = Simulation(maze(mixed))
    sim.step(150)
    request = DeliveryRequest(constraints=PhysicalConstraints(max_transport_height_m=.17,
                                                              avoid_contact=("fragile_object",)))
    source = sim.capture()
    original = predict(source, request, fast_only=True)
    plan = predict(source, request)
    print("maze", mixed, "fast", original.prediction_ms, original.status,
          "full", plan.prediction_ms, plan.search_ms, [(c.strategy.name, c.outcome.reason_code) for c in plan.candidates])
    assert original.selected is None
    assert plan.selected is not None
    assert plan.selected.strategy.name.startswith("Spatial route")
    assert sum(s.name == "transport" for s in plan.selected.strategy.stages) >= 5
    actual = execute(sim, request, plan)
    print("live", actual, "waypoints", len(plan.selected.strategy.stages))
    assert actual.delivered
    assert not actual.unintended_contacts
    assert not actual.contract_violations
    assert actual.max_transport_height_m <= .17


def test_completely_blocked_workspace():
    wall = SceneObject("full", "Full barrier", 0, "wall", (0, 0), (.058, 1., .26))
    sim = Simulation(WorkspaceConfig(wall_enabled=False, obstacles=(wall,)))
    sim.step(150)
    request = DeliveryRequest(constraints=PhysicalConstraints(max_transport_height_m=.17))
    source = sim.capture()
    assert predict(source, request, fast_only=True).selected is None
    plan = predict(source, request)
    assert plan.status == "no_valid_candidate"
    assert plan.selected is None
    assert plan.candidates[0].outcome.reason_code == "collision"


def test_physics_rejects_geometrically_clear_route_on_tilt():
    sim = Simulation(maze())
    sim.step(150)
    request = DeliveryRequest(constraints=PhysicalConstraints(max_transport_height_m=.17, max_tilt_deg=.000001))
    plan = predict(sim.capture(), request)
    searched = [item for item in plan.candidates if item.strategy.name.startswith("Spatial route")]
    assert len(searched) >= 2
    assert all(item.outcome.reason_code == "tilt_limit" for item in searched)
    assert plan.selected is None


def test_new_staggered_obstacle_during_held_transport():
    from groundtruth.environment import EnvironmentEdit, prepare_edit

    sim = Simulation(maze(count=2))
    sim.step(150)
    request = DeliveryRequest(constraints=PhysicalConstraints(max_transport_height_m=.17,
                                                              avoid_contact=("fragile_object",)))
    initial = predict(sim.capture(), request)
    assert initial.selected is not None
    runner = StrategyRunner(sim, request, initial.selected.strategy)
    for _ in range(3500):
        runner.tick(sim)
        if runner.phase == "transport":
            break
        sim.step()
    assert sim.world_state().robot.gripping == "blue_box"
    replacement = prepare_edit(sim, EnvironmentEdit(), maze().obstacles)
    sim.adopt_workspace(replacement)
    sim.robot.stop()
    sim.step(150)
    origins = {name: position for name, position, _ in runner.protected.values()}
    plan = predict(sim.capture(), request, Continuation(origins, 15.))
    print("continuation", plan.prediction_ms, plan.search_ms, [(c.strategy.name, c.outcome.reason_code) for c in plan.candidates])
    assert plan.request == request
    assert plan.selected and plan.selected.strategy.name.startswith("Spatial route")
    assert sum(s.name == "transport" for s in plan.selected.strategy.stages) >= 5
    assert all(s.name not in ("pickup", "grasp") for s in plan.selected.strategy.stages)
    outcome = execute(sim, request, plan, origins)
    print("continued", outcome)
    assert outcome.delivered and not outcome.unintended_contacts and not outcome.contract_violations
    assert outcome.max_transport_height_m <= .17
