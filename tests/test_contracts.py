from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.contracts import (
    ContractError,
    Interpretation,
    available_references,
    compile_contract,
)
from groundtruth.language import Inference, LanguageError, OllamaProvider
from groundtruth.simulation import Simulation
from groundtruth.world import WorkspaceConfig

OBJECTIVE = "Move the blue box into the green area"
RED = "Never touch the red object"
HEIGHT = "Don't lift it above 17 centimeters"


def parsed(*clauses):
    return Interpretation.model_validate({
        "clauses": [{"kind": kind, "quote": quote} for kind, quote in clauses],
    })


@pytest.fixture
def inventory():
    return available_references(Simulation().world_state())


def test_complete_contract_with_normalized_units(inventory):
    instructions = [
        ("deliver", OBJECTIVE),
        ("avoid_contact", RED),
        ("height", "Maximum payload height is 170 mm"),
        ("tilt", "Limit payload tilt to 12 degrees"),
        ("displacement", "Limit displacement of the red object to 0.5 centimeters"),
        ("prefer_shortest", "Choose the shortest valid path"),
        ("stop_if_no_plan", "If no valid strategy is found, stop and notify me"),
        ("fresh_if_stale", "If the workspace changes before execution, require a fresh prediction"),
    ]
    contract = compile_contract(". ".join(quote for _, quote in instructions), parsed(*instructions), inventory)
    goal = contract.delivery
    assert goal.target == "blue_box"
    assert goal.destination == "destination"
    assert goal.constraints.max_transport_height_m == pytest.approx(.17)
    assert goal.constraints.max_tilt_deg == 12
    assert goal.constraints.avoid_contact == ("fragile_object",)
    assert goal.constraints.protected_displacement_m == {"fragile_object": .005}
    assert goal.constraints.prefer_shorter
    assert contract.conditional_rules.on_no_valid_strategy == "stop_and_notify"
    assert contract.conditional_rules.on_stale_plan == "require_fresh_prediction"


@pytest.mark.parametrize("value", ["17 centimeters", "170 millimeters", "0.17 meters", "0.17m"])
def test_compound_objective_and_height_are_fully_validated(inventory, value):
    text = f"{OBJECTIVE} without lifting it above {value}."
    contract = compile_contract(text, parsed(("deliver", text)), inventory)
    assert contract.delivery.constraints.max_transport_height_m == pytest.approx(.17)


@pytest.mark.parametrize(("kind", "quote", "error"), [
    ("deliver", "Move the purple cylinder into the green area", "Unknown or ambiguous"),
    ("unsupported", "Replan while the arm is moving", "cannot enforce"),
    ("height", "Don't lift it above 17 degrees", "Use degrees for tilt"),
    ("ambiguous", "Move it somewhere else", "needs clarification"),
    ("avoid_contact", "Never touch the blue box", "cannot also be a protected object"),
    ("allow_contact", "Allow contact with the red object", "Could not verify"),
])
def test_rejects_unknown_unsupported_and_conflicting_rules(inventory, kind, quote, error):
    initial = compile_contract(OBJECTIVE, parsed(("deliver", OBJECTIVE)), inventory)
    with pytest.raises(ContractError, match=error):
        compile_contract(quote, parsed((kind, quote)), inventory, initial)


def test_missing_wall_reference_rejected():
    world = Simulation(WorkspaceConfig(wall_enabled=False)).world_state()
    instruction = f"{OBJECTIVE}. Never touch the wall."
    response = parsed(("deliver", OBJECTIVE), ("avoid_contact", "Never touch the wall"))
    with pytest.raises(ContractError, match="Unknown or ambiguous"):
        compile_contract(instruction, response, available_references(world))


def test_never_drops_unmapped_text_or_accepts_invented_clauses(inventory):
    with pytest.raises(ContractError, match="left unvalidated"):
        compile_contract(f"{OBJECTIVE}. {RED}.", parsed(("deliver", OBJECTIVE)), inventory)
    with pytest.raises(ContractError, match="missing or overlaps"):
        compile_contract(OBJECTIVE, parsed(("deliver", OBJECTIVE), ("avoid_contact", RED)), inventory)
    with pytest.raises(ContractError, match="Conflicting instructions"):
        quotes = ["Maximum height is 17 cm", "Maximum height is 15 cm"]
        compile_contract(
            f"{OBJECTIVE}. {'. '.join(quotes)}.",
            parsed(("deliver", OBJECTIVE), *(("height", quote) for quote in quotes)), inventory,
        )


def test_edit_preserves_objective_and_other_rules(inventory):
    initial = compile_contract(
        f"{OBJECTIVE}. {RED}.", parsed(("deliver", OBJECTIVE), ("avoid_contact", RED)), inventory,
    )
    edited = compile_contract(HEIGHT, parsed(("height", HEIGHT)), inventory, initial)
    assert edited.delivery.target == initial.delivery.target
    assert edited.delivery.destination == initial.delivery.destination
    assert edited.delivery.constraints.avoid_contact == ("fragile_object",)
    assert edited.delivery.constraints.max_transport_height_m == .17
    text = "Remove the height restriction"
    restored = compile_contract(text, parsed(("remove_height", text)), inventory, edited)
    assert restored == initial
    assert compile_contract(HEIGHT, parsed(("remove_height", HEIGHT)), inventory, initial) == edited


@pytest.mark.parametrize(("phrase", "inclusive"), [
    ("Never lift the box above 17 centimeters", True),
    ("Do not lift it higher than 17 cm", True),
    ("Keep the payload below 0.17 meters", False),
    ("The maximum payload height is 170 mm", True),
])
def test_height_phrasings_preserve_boundary(inventory, phrase, inclusive):
    contract = compile_contract(
        f"{OBJECTIVE}. {phrase}.", parsed(("deliver", OBJECTIVE), ("height", phrase)), inventory,
    )
    constraints = contract.delivery.constraints
    assert constraints.max_transport_height_m == .17
    assert constraints.transport_height_inclusive is inclusive
    assert not constraints.violates_transport_height(.1699999)
    assert constraints.violates_transport_height(.17) is not inclusive
    assert constraints.violates_transport_height(.1700001)


def test_grouped_constraints_are_both_verified(inventory):
    grouped = f"{RED} and never lift the box above 17 centimeters"
    contract = compile_contract(
        f"{OBJECTIVE}. {grouped}.", parsed(("deliver", OBJECTIVE), ("avoid_contact", grouped)), inventory,
    )
    assert contract.delivery.constraints.avoid_contact == ("fragile_object",)
    assert contract.delivery.constraints.max_transport_height_m == .17
    with pytest.raises(ContractError):
        unsupported = f"{grouped} and wait ten seconds"
        compile_contract(
            f"{OBJECTIVE}. {unsupported}.", parsed(("deliver", OBJECTIVE), ("avoid_contact", unsupported)),
            inventory,
        )


def test_height_limit_rejects_a_different_named_object(inventory):
    phrase = "Never lift the red object above 17 centimeters"
    with pytest.raises(ContractError, match="delivery target"):
        compile_contract(
            f"{OBJECTIVE}. {phrase}.", parsed(("deliver", OBJECTIVE), ("height", phrase)), inventory,
        )
    exact = "Keep the payload at 0.17 meters"
    with pytest.raises(ContractError, match="Could not verify"):
        compile_contract(
            f"{OBJECTIVE}. {exact}.", parsed(("deliver", OBJECTIVE), ("height", exact)), inventory,
        )


class StubProvider:
    model = "qwen3:4b"

    def availability(self):
        return {"available": True, "model": self.model}

    def interpret(self, instruction, inventory, previous):
        assert "blue_box" in inventory
        if previous:
            assert previous.delivery.target == "blue_box"
        kind = "deliver" if previous is None else "height"
        return Inference(parsed((kind, instruction)), self.model, 12.0)


def test_mission_api_edits_invalidate_plan_and_require_new_prediction():
    with TestClient(create_app(language=StubProvider())) as client:
        deadline = monotonic() + 3
        while client.get("/api/state").json()["world"]["time"] < .15:
            assert monotonic() < deadline, "The physics worker did not reach the settled test state."
            sleep(.01)
        assert client.get("/api/language/status").json()["available"]
        mission = client.post("/api/missions/interpret", json={"instruction": OBJECTIVE}).json()
        assert mission["inference_ms"] == 12
        assert client.get("/api/execution").json() is None
        mission_path = f"/api/missions/{mission['mission_id']}/plans"
        old = client.post(mission_path, json={"revision": 1}).json()
        assert old["selected_index"] is not None

        edit = client.post("/api/missions/interpret", json={
            "instruction": "Maximum payload height is 3 cm",
            "mission_id": mission["mission_id"], "revision": 1,
        }).json()
        assert edit["revision"] == 2
        assert client.post(f"/api/plans/{old['id']}/execute").status_code == 409
        assert client.post(mission_path, json={"revision": 1}).status_code == 409
        new = client.post(mission_path, json={"revision": 2}).json()
        assert new["status"] == "no_valid_candidate"
        assert client.post(f"/api/plans/{new['id']}/execute").status_code == 409
        assert client.get("/api/execution").json() is None


def test_ollama_uses_schema_disables_thinking_and_validates_response(monkeypatch, inventory):
    provider = OllamaProvider(model="qwen3:1.7b")

    def request(path, timeout, payload=None):
        if path == "/api/tags":
            return {"models": [{"name": provider.model}]}
        assert path == "/api/chat"
        assert timeout > 0
        assert payload["format"] == Interpretation.model_json_schema()
        assert payload["think"] is False
        assert payload["stream"] is False
        return {"done": True, "message": {"content": "{}", "thinking": "private-use-only"}}

    monkeypatch.setattr(provider, "_request", request)
    with pytest.raises(LanguageError, match="invalid structured") as raised:
        provider.interpret(OBJECTIVE, inventory, None)
    assert raised.value.code == "invalid_response"
    assert raised.value.inference_ms > 0
    assert "private-use-only" not in str(raised.value)


def test_unavailable_ollama_keeps_physics_working(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("Connection refused")

    monkeypatch.setattr("groundtruth.language.HTTPConnection", lambda *a, **k: SimpleNamespace(
        request=offline, close=lambda: None,
    ))
    with TestClient(create_app(language=OllamaProvider(model="qwen3:4b"))) as client:
        assert client.get("/api/language/status").json()["available"] is False
        response = client.post("/api/missions/interpret", json={"instruction": OBJECTIVE})
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "ollama_unavailable"
        assert client.get("/api/state").json()["simulation"] == "running"
        assert client.get("/api/execution").json() is None
