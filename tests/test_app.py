from datetime import datetime
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.world import WorkspaceConfig


def test_studio_commands_and_telemetry():
    config = WorkspaceConfig(wall_center_xy=(.1, .05), wall_dimensions=(.08, .3, .17))
    with TestClient(create_app(config)) as client:
        assert "Physical workspace" in client.get("/").text
        assert client.get("/static/studio.js").status_code == 200
        initial = client.get("/api/state").json()
        assert client.put("/api/camera", json={"view": "top", "zoom": 2}).json() == {"view": "top", "zoom": 2}
        assert client.put("/api/camera", json={"view": "orbit"}).status_code == 422
        assert client.put("/api/camera", json={"view": "front", "zoom": 4}).status_code == 422
        assert client.get("/api/camera").json()["view"] == "top"
        assert client.get("/api/state").json()["workspace_revision"] == initial["workspace_revision"]
        assert initial["simulation"] == "running"
        wall = initial["world"]["wall"]
        assert wall["position"] == pytest.approx((.1, .05, .085))
        assert wall["dimensions"] == pytest.approx((.08, .3, .17))
        assert client.post("/api/robot/move", json={"x": 3, "y": 0, "z": .2}).status_code == 422
        target = (-.37, .05, .28)
        assert client.post("/api/robot/move", json=dict(zip("xyz", target))).status_code == 204
        with client.websocket_connect("/ws/state") as socket:
            for _ in range(10):
                robot = socket.receive_json()["world"]["robot"]
                if robot["target"] == pytest.approx(target):
                    break
            assert robot["target"] == pytest.approx(target)

        for route in ("robot/grasp", "robot/release", "robot/stop", "reset"):
            assert client.post(f"/api/{route}").status_code == 204


def create_delivery(client, **constraints):
    deadline = monotonic() + 3
    while client.get("/api/state").json()["world"]["time"] < .15:
        assert monotonic() < deadline, "Physics did not reach the settled starting state."
        sleep(.01)
    response = client.post("/api/plans", json={
        "target": "blue_box", "destination": "destination", "constraints": constraints,
    })
    assert response.status_code == 201, response.text
    return response.json()


def test_scene_editor_creates_and_independently_edits_physical_objects():
    with TestClient(create_app(WorkspaceConfig(wall_enabled=False))) as client:
        old = create_delivery(client)
        created = []
        for kind, center, dimensions in [
            ("box", [0, 0], [.10, .18, .20]),
            ("wall", [.30, .27], [.07, .16, .21]),
            ("cylinder", [-.25, .29], [.11, .11, .18]),
        ]:
            result = client.post("/api/scene/objects", json={
                "kind": kind, "center_xy": center, "dimensions": dimensions,
            })
            assert result.status_code == 201, result.text
            created.append(result.json())
        assert len({item["id"] for item in created}) == 3
        assert client.post(f"/api/plans/{old['id']}/execute").status_code == 409
        fresh = create_delivery(client)
        collision = fresh["candidates"][0]["outcome"]
        assert any(created[0]["id"] in pair for pair in collision["unintended_contacts"])
        cylinder = created[-1]
        url = f"/api/scene/objects/{cylinder['id']}"
        assert client.put(url, json={"center_xy": [-.45, 0], "dimensions": [.11, .11, .18]}).status_code == 422
        assert client.put(url, json={"center_xy": [-.18, .30], "dimensions": [.14, .14, .21]}).status_code == 200
        assert client.delete(url).status_code == 204
        remaining = client.get("/api/state").json()["environment"]["obstacles"]
        assert {item["id"] for item in remaining} == {item["id"] for item in created[:2]}


def test_predict_and_execute_live_delivery_api():
    with TestClient(create_app()) as client:
        plan = create_delivery(client)
        plan_url = f"/api/plans/{plan['id']}"
        assert client.get(plan_url).json() == plan
        metrics = client.get(f"{plan_url}/metrics").json()
        assert metrics["candidate_count"] == 5
        assert metrics["valid_count"] == 3
        assert all(ms > 0 for ms in metrics["rollout_ms"])
        selected = plan["candidates"][plan["selected_index"]]
        assert selected["strategy"]["name"] == "Over obstacles"
        assert [event["state"] for event in plan["timeline"]] == ["planning", "rejected", "selected"]
        assert all(datetime.fromisoformat(event["timestamp"]).utcoffset() is not None for event in plan["timeline"])
        for future in plan["candidates"]:
            samples = future["trajectory"]
            assert samples[0]["time_s"] == 0
            assert samples[-1]["time_s"] == pytest.approx(future["outcome"]["duration_s"])
            assert samples[-1]["payload"] == pytest.approx(future["outcome"]["final_position"])
        assert client.post(f"{plan_url}/execute").status_code == 202
        assert client.post("/api/robot/grasp").status_code == 409

        deadline = monotonic() + 12
        while monotonic() < deadline:
            execution = client.get("/api/execution").json()
            if execution["state"] != "running":
                break
            sleep(.1)
        assert execution["state"] == "completed", execution
        assert execution["plan_id"] == plan["id"]
        actual = execution["outcome"]
        predicted = selected["outcome"]
        assert actual["final_position"] == pytest.approx(predicted["final_position"], abs=.005)
        assert actual["duration_s"] == pytest.approx(predicted["duration_s"], abs=.05)
        live = client.get("/api/state").json()["live_metrics"]
        assert live["unintended_contacts"] == live["contract_violations"] == 0
        assert live["peak_payload_height_m"] == actual["max_transport_height_m"]
        assert client.post(f"{plan_url}/execute").status_code == 409
        print(
            f"\nLive API: {metrics['candidate_count']} candidates in {metrics['prediction_ms']:.1f} ms. "
            f"Delivered in {actual['duration_s']:.3f} simulation seconds "
            f"at {actual['final_position']}."
        )


def test_invalid_or_stale_plan_cannot_execute_and_stop_interrupts():
    with TestClient(create_app(WorkspaceConfig(wall_enabled=False))) as client:
        invalid = create_delivery(client, max_transport_height_m=.03)
        assert invalid["status"] == "no_valid_candidate"
        assert client.post(f"/api/plans/{invalid['id']}/execute").status_code == 409
        assert client.get("/api/execution").json() is None

        stale = create_delivery(client)
        assert client.post("/api/reset").status_code == 204
        response = client.post(f"/api/plans/{stale['id']}/execute")
        assert response.status_code == 409
        assert "changed since planning" in response.json()["detail"]
        assert client.get("/api/execution").json() is None

        valid = create_delivery(client)
        assert client.post(f"/api/plans/{valid['id']}/execute").status_code == 202
        assert client.post("/api/robot/stop").status_code == 204
        execution = client.get("/api/execution").json()
        assert execution["state"] == "stopped"
        assert execution["outcome"]["reason_code"] == "interrupted"
