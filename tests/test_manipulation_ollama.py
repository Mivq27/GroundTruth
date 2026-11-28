import os
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.world import SceneObject, WorkspaceConfig

pytestmark = pytest.mark.skipif(os.getenv("GROUNDTRUTH_TEST_OLLAMA") != "1", reason="Needs local Ollama")


def interpret(client, instruction, previous=None):
    payload = {"instruction": instruction}
    if previous:
        payload.update(mission_id=previous["mission_id"], revision=previous["revision"])
    response = client.post("/api/missions/interpret", json=payload)
    print("LLM", instruction, response.status_code, response.json().get("inference_ms"), flush=True)
    assert response.status_code == 200, response.text
    return response.json()


def run_mission(client, mission):
    response = client.post(f"/api/missions/{mission['mission_id']}/plans", json={"revision": mission["revision"]})
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan["selected_index"] is not None, plan["explanation"]
    assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 202
    deadline = monotonic() + 15
    while monotonic() < deadline:
        status = client.get("/api/execution").json()
        if status["state"] in ("completed", "blocked", "stopped"):
            break
        sleep(.05)
    print("LIVE", mission["contract"]["delivery"]["destination"], plan["prediction_ms"], status["outcome"], flush=True)
    assert status["state"] == "completed"
    assert status["outcome"]["unintended_contacts"] == []
    assert status["outcome"]["contract_violations"] == []
    assert client.post("/api/reset").status_code == 204
    return status["outcome"]


def test_local_ollama_spatial_objectives_and_live_stack():
    config = WorkspaceConfig(wall_enabled=False, obstacles=(
        SceneObject("obstacle_111111111111", "Cylinder 1", 0, "cylinder", (.20, .24), (.11, .11, .18)),
        SceneObject("obstacle_222222222222", "Wall 2", 1, "wall", (0, -.37), (.06, .16, .16)),
        SceneObject("obstacle_333333333333", "Wall 3", 2, "wall", (.45, -.37), (.06, .16, .16)),
    ))
    with TestClient(create_app(config)) as client:
        for phrase in (
            "Put the blue box on top of the red box.",
            "Put the blue one on the red one.",
            "Stack the blue box on the red box.",
            "Pon la caja azul encima de la roja.",
            "Mets la boîte bleue sur la rouge.",
        ):
            stack = interpret(client, phrase)
            assert stack["contract"]["delivery"]["target"] == "blue_box"
            assert stack["contract"]["delivery"]["destination"]["references"] == ["fragile_object"]
            assert stack["contract"]["delivery"]["destination"]["kind"] == "on_top"

        stacked = run_mission(client, stack)
        assert stacked["final_position"] == pytest.approx([.21, -.23, .16], abs=.008)
        assert stacked["protected_displacement_m"]["fragile_object"] < .003
        adjacent = interpret(client, "Leave it next to the cylinder.", stack)
        assert adjacent["contract"]["delivery"]["destination"]["kind"] == "next_to"
        assert adjacent["contract"]["delivery"]["destination"]["references"] == ["obstacle_111111111111"]
        run_mission(client, adjacent)
        between = interpret(client, "Put it between those two walls.", adjacent)
        assert between["contract"]["delivery"]["destination"]["kind"] == "between"
        assert set(between["contract"]["delivery"]["destination"]["references"]) == {
            "obstacle_222222222222", "obstacle_333333333333",
        }
        assert run_mission(client, between)["final_position"][:2] == pytest.approx([.225, -.37], abs=.018)
        alternative = interpret(client, "Put the red box at x 0.41, y 0.10.")
        assert alternative["contract"]["delivery"]["target"] == "fragile_object"
        assert alternative["contract"]["delivery"]["destination"]["position"] == [.41, .10]

        assert run_mission(client, alternative)["final_position"] == pytest.approx([.41, .10, .06], abs=.012)
