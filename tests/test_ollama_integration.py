import json
import os
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.world import WorkspaceConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("GROUNDTRUTH_TEST_OLLAMA") != "1",
    reason="Set GROUNDTRUTH_TEST_OLLAMA=1 to run real local inference.",
)


def interpret(client, label, instruction, previous=None):
    body = {"instruction": instruction}
    if previous:
        body.update(mission_id=previous["mission_id"], revision=previous["revision"])
    response = client.post("/api/missions/interpret", json=body)
    print(label, response.status_code, json.dumps(response.json(), ensure_ascii=True), flush=True)
    return response


def predict(client, mission):
    response = client.post(
        f"/api/missions/{mission['mission_id']}/plans", json={"revision": mission["revision"]},
    )
    assert response.status_code == 201, response.text
    plan = response.json()
    print(
        "Prediction", round(plan["prediction_ms"], 1), plan["selected_index"],
        [(c["strategy"]["name"], c["outcome"]["reason_code"]) for c in plan["candidates"]],
        flush=True,
    )
    return plan


def test_actual_ollama_mujoco_missions():
    with TestClient(create_app()) as client:
        assert client.get("/api/language/status").json()["available"]
        a_response = interpret(client, "A", "Move the blue box into the green area.")
        assert a_response.status_code == 200
        a = a_response.json()
        a_plan = predict(client, a)
        assert a_plan["selected_index"] is not None

        b_response = interpret(client, "B", "Move the blue box into the green area without lifting it above 17 centimeters.")
        assert b_response.status_code == 200
        b = b_response.json()
        assert b["contract"]["delivery"]["constraints"]["max_transport_height_m"] == .17
        b_plan = predict(client, b)
        assert b_plan["candidates"][b_plan["selected_index"]]["strategy"]["name"] == "+Y side"

        c_response = interpret(client, "C", "Move the blue box into the green area. Never touch the red object.")
        assert c_response.status_code == 200
        c = c_response.json()
        assert c["contract"]["delivery"]["constraints"]["avoid_contact"] == ["fragile_object"]
        assert any(item["outcome"]["reason_code"] == "forbidden_contact" for item in predict(client, c)["candidates"])

        d_response = interpret(client, "D", "Move the blue box into the green area without lifting it above 3 centimeters.")
        assert d_response.status_code == 200
        d = d_response.json()
        d_plan = predict(client, d)
        assert d_plan["status"] == "no_valid_candidate"
        assert client.post(f"/api/plans/{d_plan['id']}/execute").status_code == 409

        assert interpret(client, "E", "Move the purple cylinder into the green area.").status_code == 422
        assert client.get("/api/execution").json() is None

        f_response = interpret(client, "F", "Actually, don't lift it above 17 centimeters.", a)
        assert f_response.status_code == 200
        f = f_response.json()
        assert f["contract"] == b["contract"]
        assert f["revision"] == a["revision"] + 1
        assert client.post(f"/api/plans/{a_plan['id']}/execute").status_code == 409
        assert predict(client, f)["selected_index"] is not None

        assert client.post(f"/api/plans/{b_plan['id']}/execute").status_code == 202
        deadline = monotonic() + 20
        while monotonic() < deadline:
            execution = client.get("/api/execution").json()
            if execution["state"] != "running":
                break
            sleep(.1)
        print("Execution", json.dumps(execution), flush=True)
        assert execution["state"] == "completed"
        assert execution["outcome"]["unintended_contacts"] == []
        assert execution["outcome"]["max_transport_height_m"] <= .17


def test_real_natural_language_contract_survives_adaptation():
    with TestClient(create_app(WorkspaceConfig(wall_enabled=False))) as client:
        response = interpret(
            client, "Adaptive", "Move the blue box into the green area without lifting it above 17 centimeters. "
            "Never touch the red object.",
        )
        assert response.status_code == 200
        mission = response.json()
        plan = predict(client, mission)
        assert plan["request"]["constraints"]["avoid_contact"] == ["fragile_object"]
        assert plan["request"]["constraints"]["max_transport_height_m"] == .17
        assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 202
        deadline = monotonic() + 10
        while monotonic() < deadline:
            world = client.get("/api/state").json()["world"]
            if world["robot"]["position"][0] > -.37 and world["robot"]["gripping"] == "blue_box":
                break
            sleep(.015)
        else:
            pytest.fail("The robot did not start horizontal transport with the box.")
        assert client.patch("/api/environment", json={"wall": {
            "enabled": True, "center_xy": [0, 0], "dimensions": [.074, .38, .22],
        }}).status_code == 204
        deadline = monotonic() + 12
        while monotonic() < deadline:
            execution = client.get("/api/execution").json()
            if execution["state"] in ("completed", "blocked", "stopped"):
                break
            sleep(.05)
        print("Adaptive execution", json.dumps(execution), flush=True)
        assert execution["state"] == "completed"
        assert execution["plan_id"] == plan["id"]
        assert execution["strategy"] == "+Y side"
        assert execution["replan_attempts"] == 1
        assert {item["reason_code"] for item in execution["rejected_futures"]} == {
            "collision", "forbidden_contact", "height_limit",
        }
        assert execution["outcome"]["unintended_contacts"] == []
        assert execution["outcome"]["max_transport_height_m"] <= .17


def test_real_compound_named_payload_height():
    with TestClient(create_app()) as client:
        response = interpret(
            client, "Compound height", "Move the blue box into the green area. "
            "Never touch the red object and never lift the box above 17 centimeters.",
        )
        assert response.status_code == 200, response.text
        mission = response.json()
        constraints = mission["contract"]["delivery"]["constraints"]
        assert constraints["avoid_contact"] == ["fragile_object"]
        assert constraints["max_transport_height_m"] == .17
        assert constraints["transport_height_inclusive"]
        plan = predict(client, mission)
        chosen = plan["candidates"][plan["selected_index"]]
        assert chosen["strategy"]["name"] == "+Y side"
        assert chosen["outcome"]["max_transport_height_m"] <= .17
        assert chosen["outcome"]["unintended_contacts"] == []
