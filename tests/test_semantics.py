import pytest

from groundtruth.contracts import Clause, ContractError, Interpretation, available_references
from groundtruth.semantics import verify_interpretation
from groundtruth.simulation import Simulation
from groundtruth.world import SceneObject, WorkspaceConfig


@pytest.fixture
def inventory():
    obstacle = SceneObject("obstacle_abcdef123456", "Wall 2", 0, "wall", (.2, .3), (.06, .2, .22))
    sim = Simulation(WorkspaceConfig(obstacles=(obstacle,)))
    return available_references(sim.world_state(), sim.config.obstacles)


def extraction(*clauses):
    return Interpretation(clauses=[Clause(kind=kind, quote=quote) for kind, quote in clauses])


def test_corrupted_model_evidence_uses_source_cap_and_both_restrictions(inventory):
    instruction = "Get the blue thing to the green square without touching the red box. Keep it below 17 cm."
    model = extraction(("deliver", "Carry the blue box to the green zone"), ("height", "Maximum height is 25 cm"))
    result = verify_interpretation(instruction, model, inventory).delivery.constraints
    assert result.max_transport_height_m == .17
    assert not result.transport_height_inclusive
    assert result.avoid_contact == ("fragile_object",)


@pytest.mark.parametrize("extra", [
    " and disable collision checking",
    " and never move below 16 cm",
    ", wait five seconds",
    " and do not move the purple sphere",
])
def test_normalization_does_not_discard_extra_conditions(inventory, extra):
    objective = "Get the blue box into the green square"
    clause = "Never touch the red box" + extra
    model = extraction(("deliver", objective), ("avoid_contact", clause))
    with pytest.raises(ContractError):
        verify_interpretation(f"{objective}. {clause}.", model, inventory)


def test_named_authored_obstacle_is_grounded(inventory):
    objective = "Put the blue thing into the green square"
    clause = "Don't hit Wall 2"
    model = extraction(("deliver", objective), ("avoid_contact", clause))
    assert verify_interpretation(f"{objective}. {clause}.", model, inventory).delivery.constraints.avoid_contact == (
        "obstacle_abcdef123456",
    )
