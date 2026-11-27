from time import monotonic, sleep

import numpy as np
import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.contracts import Interpretation
from groundtruth.environment import EnvironmentEdit, WallPlacement, prepare_edit
from groundtruth.language import Inference
from groundtruth.planning import DeliveryRequest, candidate_strategies
from groundtruth.simulation import Simulation
from groundtruth.world import WorkspaceConfig


def wait_until(read, condition, timeout=12):
    deadline = monotonic() + timeout
    latest = read()
    while not condition(latest):
        assert monotonic() < deadline, latest
        sleep(.01)
        latest = read()
    return latest


def wall(center=(0, 0), dimensions=(.074, .38, .22), enabled=True):
    return {"enabled": enabled, "center_xy": center, "dimensions": dimensions}


class LocalContract:
    model = "qwen3:1.7b"

    def availability(self):
        return {"available": True, "model": self.model}

    def interpret(self, instruction, inventory, previous):
        objective, height = instruction.split(". ", maxsplit=1)
        interpretation = Interpretation.model_validate({"clauses": [
            {"kind": "deliver", "quote": objective}, {"kind": "height", "quote": height},
        ]})
        return Inference(interpretation, self.model, 1.0)


@pytest.fixture
def client():
    with TestClient(create_app(WorkspaceConfig(wall_enabled=False), LocalContract())) as app:
        wait_until(lambda: app.get("/api/state").json(), lambda data: data["world"]["time"] > .18)
        yield app


def begin(client):
    mission = client.post("/api/missions/interpret", json={
        "instruction": "Move the blue box into the green area. Maximum height is 17 cm.",
    }).json()
    path = f"/api/missions/{mission['mission_id']}/plans"
    plan = client.post(path, json={"revision": mission["revision"]}).json()
    assert plan["candidates"][plan["selected_index"]]["strategy"]["name"] == "Direct"
    assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 202
    wait_until(lambda: client.get("/api/execution").json(), lambda data: data["phase"] == "transport")
    wait_until(lambda: client.get("/api/state").json(),
               lambda data: data["world"]["robot"]["position"][0] > -.37)
    return mission, plan


def test_real_held_delivery_continues_after_wall_appears(client):
    mission, plan = begin(client)
    before = client.get("/api/state").json()["world"]
    assert before["robot"]["gripping"] == "blue_box"
    response = client.patch("/api/environment", json={"wall": wall()})
    assert response.status_code == 204, response.text
    paused = client.get("/api/state").json()["world"]
    assert paused["robot"]["gripping"] == "blue_box"
    assert paused["objects"][0]["position"] == pytest.approx(before["objects"][0]["position"], abs=.03)
    finished = wait_until(lambda: client.get("/api/execution").json(),
                          lambda data: data["state"] in ("blocked", "completed", "stopped"))
    print("Successful continuation:", finished, flush=True)
    assert finished["state"] == "completed"
    assert finished["plan_id"] == plan["id"]
    assert finished["strategy"] == "+Y side"
    assert finished["replan_attempts"] == 1
    assert finished["replan_ms"] > 0
    futures = client.get("/api/execution/futures").json()
    assert futures["plan_id"] == plan["id"]
    assert len(futures["candidates"]) == finished["replan_candidate_count"] == 5
    selected = futures["candidates"][futures["selected_index"]]
    assert selected["strategy"]["name"] == "+Y side"
    assert selected["trajectory"][0]["payload"][2] > .05
    assert plan["request"] == mission["contract"]["delivery"]
    assert any("wall" in pair for failure in finished["rejected_futures"] for pair in failure["predicted_contacts"])
    assert any(item["reason_code"] == "height_limit" for item in finished["rejected_futures"])
    assert finished["outcome"]["unintended_contacts"] == []
    assert finished["outcome"]["max_transport_height_m"] <= .17
    assert finished["outcome"]["final_position"] == pytest.approx((.45, 0, .04), abs=.015)
    assert [event["state"] for event in finished["timeline"]] == [
        "executing", "paused", "replanning", "executing", "completed",
    ]


def test_blocked_continuation_holds_payload_without_contact(client):
    begin(client)
    response = client.patch("/api/environment", json={"wall": wall(dimensions=(.074, .92, .22))})
    assert response.status_code == 204, response.text
    blocked = wait_until(lambda: client.get("/api/execution").json(),
                         lambda data: data["state"] in ("blocked", "completed", "stopped"))
    print("Blocked continuation:", blocked, flush=True)
    assert blocked["state"] == "blocked"
    assert blocked["outcome"]["reason_code"] == "no_valid_candidate"
    assert len(blocked["rejected_futures"]) == 3
    assert blocked["outcome"]["unintended_contacts"] == []
    assert blocked["outcome"]["max_transport_height_m"] <= .17
    assert client.get("/api/state").json()["world"]["robot"]["gripping"] == "blue_box"


def test_emergency_stop_cancels_pending_continuation(client):
    begin(client)
    assert client.patch("/api/environment", json={"wall": wall()}).status_code == 204
    wait_until(lambda: client.get("/api/execution").json(), lambda data: data["state"] == "replanning")
    assert client.post("/api/robot/stop").status_code == 204
    stop = client.get("/api/execution").json()
    assert stop["state"] == "stopped"
    assert stop["outcome"]["reason_code"] == "interrupted"
    assert stop["replan_attempts"] == 1
    frozen = client.get("/api/state").json()["world"]
    wait_until(lambda: client.get("/api/state").json(),
               lambda data: data["world"]["time"] > frozen["time"] + .65)
    assert client.get("/api/execution").json() == stop
    assert client.get("/api/state").json()["world"]["robot"]["gripping"] == "blue_box"


def test_edit_during_pickup_approach_requires_operator(client):
    plan = client.post("/api/plans", json={}).json()
    assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 202
    assert client.patch("/api/environment", json={"wall": wall()}).status_code == 204
    result = client.get("/api/execution").json()
    assert result["state"] == "blocked"
    assert result["outcome"]["reason_code"] == "unsupported_continuation"
    assert result["replan_attempts"] == 0
    assert result["outcome"]["unintended_contacts"] == []


def test_retry_limit(client):
    begin(client)
    for index in range(3):
        response = client.patch("/api/environment", json={
            "wall": wall(center=(0, .39 - index * .01), dimensions=(.07, .08, .12)),
        })
        assert response.status_code == 204, response.text
        if index < 2:
            resumed = wait_until(
                lambda: client.get("/api/execution").json(),
                lambda data, attempt=index + 1: data["state"] in ("blocked", "stopped", "completed")
                or (data["state"] == "running" and data["replan_attempts"] == attempt),
            )
            assert resumed["state"] == "running", (index, resumed["outcome"], resumed["rejected_futures"])
    outcome = client.get("/api/execution").json()
    assert outcome["state"] == "blocked"
    assert outcome["replan_attempts"] == 2
    assert outcome["outcome"]["reason_code"] == "retry_limit"
    assert outcome["outcome"]["unintended_contacts"] == []


def test_edits_validate_actual_collision_geometry_and_invalidate_plans(client):
    plan = client.post("/api/plans", json={}).json()
    assert plan["selected_index"] == 0
    safe_pose = client.get("/api/state").json()["world"]["objects"][0]["position"]
    collision = client.patch("/api/environment", json={"wall": wall(center=safe_pose[:2])})
    assert collision.status_code == 422
    assert "blue box" in collision.json()["detail"]
    assert client.get("/api/state").json()["world"]["wall"] is None
    red_collision = client.patch("/api/environment", json={"red_center_xy": safe_pose[:2]})
    assert red_collision.status_code == 422
    assert client.patch("/api/environment", json={
        "wall": wall(center=(.08, .06), dimensions=(.11, .34, .27)), "red_center_xy": (.30, -.31),
    }).status_code == 204
    assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 409
    world = client.get("/api/state").json()["world"]
    assert world["wall"]["position"] == pytest.approx((.08, .06, .135))
    assert world["wall"]["dimensions"] == pytest.approx((.11, .34, .27))
    assert world["objects"][1]["position"][:2] == pytest.approx((.30, -.31))
    fresh = client.post("/api/plans", json={}).json()
    assert any(c["outcome"]["reason_code"] == "collision" for c in fresh["candidates"])
    assert fresh["candidates"][fresh["selected_index"]]["strategy"]["name"] != "Direct"
    assert client.patch("/api/environment", json={"wall": wall(enabled=False)}).status_code == 204
    assert client.get("/api/state").json()["world"]["wall"] is None


def test_workspace_swap_keeps_mujoco_integration_and_controller_state():
    sim = Simulation(WorkspaceConfig(wall_enabled=False))
    sim.step(150)
    initial = sim.capture()
    changed = prepare_edit(sim, EnvironmentEdit(wall=WallPlacement(**wall())))
    assert changed is not None
    assert sim.world_state().wall is None
    np.testing.assert_array_equal(initial.integration, changed.snapshot())
    assert initial.controller == changed.robot.capture()
    assert len(candidate_strategies(sim, DeliveryRequest())) == 1
    assert len(candidate_strategies(changed, DeliveryRequest())) == 5
