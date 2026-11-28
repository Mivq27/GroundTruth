import os
from math import dist
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from groundtruth.app import create_app
from groundtruth.contracts import Clause, ContractError, Interpretation, available_references
from groundtruth.language import OllamaProvider
from groundtruth.sequences import compile_mission
from groundtruth.simulation import Simulation


@pytest.mark.parametrize("transition", [". After, ", ", then ", ". Next, ", ". Finally, "])
def test_order_scope_and_source_coverage(transition):
    first = "Move the blue box to the green area"
    second = "Move the red box there too"
    local = "Never lift it above 17 centimeters"
    shared = "For both steps, keep the payload below 34 centimeters"
    instruction = f"{first}. {local}{transition}{second}. {shared}."
    extraction = Interpretation(clauses=[
        Clause(kind="deliver", quote=second),
        Clause(kind="height", quote=shared),
        Clause(kind="height", quote=local),
        Clause(kind="deliver", quote=first),
    ])
    inventory = available_references(Simulation().world_state())
    contract = compile_mission(instruction, extraction, inventory)
    one, two = contract.delivery, contract.next_deliveries[0]
    assert (one.target, two.target) == ("blue_box", "fragile_object")
    assert one.destination == two.destination == "destination"
    assert one.constraints.max_transport_height_m == .17
    assert one.constraints.transport_height_inclusive
    assert two.constraints.max_transport_height_m == .34
    assert not two.constraints.transport_height_inclusive
    with pytest.raises(ContractError):
        compile_mission(f"{instruction} Next, launch fireworks.", extraction, inventory)


def poll(client, predicate, timeout=30):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        state = client.get("/api/execution").json()
        if state and predicate(state):
            return state
        sleep(.035)
    pytest.fail(f"Execution did not reach the expected state: {state}")


def in_zone(objects, target):
    zone = objects["destination"]
    item = objects[target]
    assert all(abs(item["position"][i] - zone["position"][i]) + item["dimensions"][i] / 2
               <= zone["dimensions"][i] / 2 + .001 for i in (0, 1))


@pytest.mark.skipif(os.getenv("GROUNDTRUTH_TEST_OLLAMA") != "1", reason="Needs local Ollama")
@pytest.mark.parametrize(("scenario", "instruction"), [
    ("two in zone", "Move the blue box to the green area. After, move the red box into the green area too."),
    ("relocate and stack", "Move the red box to the green area, then stack the blue box on top of it."),
    ("global cap", ("Move the blue box to the green area, next move the red box there too. "
                    "For both steps, never lift the payload above 34 centimeters.")),
    ("blocked", ("Move the blue box to the green area, finally move the red box there too "
                 "without lifting it above 3 centimeters.")),
    ("stop", "Move the blue box to the green area, then move the red box there too."),
])
def test_real_sequential_mission(scenario, instruction):
    with TestClient(create_app(language=OllamaProvider("qwen3:1.7b"))) as client:
        response = client.post("/api/missions/interpret", json={"instruction": instruction})
        assert response.status_code == 200, response.text
        mission = response.json()
        deliveries = [mission["contract"]["delivery"], *mission["contract"]["next_deliveries"]]
        assert len(deliveries) == 2
        response = client.post(f"/api/missions/{mission['mission_id']}/plans", json={"revision": mission["revision"]})
        assert response.status_code == 201, response.text
        plan = response.json()
        assert plan["status"] == "ready", [(c["strategy"]["name"], c["outcome"]["reason"]) for c in plan["candidates"]]
        assert client.get("/api/execution").json() is None
        response = client.post(f"/api/plans/{plan['id']}/execute")
        assert response.status_code == 202, response.text
        assert client.post(f"/api/plans/{plan['id']}/execute").status_code == 409
        if scenario == "stop":
            poll(client, lambda state: state["step"] == 2 and state["phase"] == "transport")
            assert client.post("/api/robot/stop").status_code == 204
            sleep(.15)
        final = poll(client, lambda state: state["state"] in {"completed", "blocked", "stopped"})
        world = client.get("/api/state").json()["world"]
        objects = {obj["name"]: obj for obj in [*world["objects"], world["destination"]]}
        outcomes = final["step_outcomes"]
        print(f"{scenario}: {mission['inference_ms']:.0f} ms inference, {plan['prediction_ms']:.0f} ms initial prediction, "
              f"{final['step_prediction_ms']:.0f} ms second prediction, {final['state']}, {len(outcomes)}/2 completed, "
              f"positions={[(key, objects[key]['position']) for key in ('blue_box', 'fragile_object')]}, "
              f"height={[round(item['max_transport_height_m'], 4) for item in outcomes]}, "
              f"contacts={[item['unintended_contacts'] for item in outcomes]}, "
              f"violations={[item['contract_violations'] for item in outcomes]}, reason={final['failure_reason']}",
              flush=True)
        assert final["step"] == final["step_count"] == 2
        assert all(not item["unintended_contacts"] and not item["contract_violations"] for item in outcomes)
        if final["outcome"]:
            assert not final["outcome"]["unintended_contacts"]
            assert not final["outcome"]["contract_violations"]
        if scenario in {"blocked", "stop"}:
            assert final["state"] == ("blocked" if scenario == "blocked" else "stopped")
            assert len(outcomes) == 1
            if scenario == "blocked":
                assert dist(objects["fragile_object"]["position"], (.21, -.23, .06)) < .005
                assert deliveries[1]["constraints"]["max_transport_height_m"] == .03
                assert final["failure_reason"]
            else:
                assert world["robot"]["gripping"] == "fragile_object"
                assert objects["fragile_object"]["position"][2] > .065
            in_zone(objects, "blue_box")
            return
        assert final["state"] == "completed" and len(outcomes) == 2
        in_zone(objects, "blue_box")
        in_zone(objects, "fragile_object")
        if scenario == "relocate and stack":
            blue, red = (objects[key]["position"] for key in ("blue_box", "fragile_object"))
            assert dist(blue[:2], red[:2]) < .012 and blue[2] > red[2] + .09
            with client.websocket_connect("/ws/state") as socket:
                execution = socket.receive_json()["execution"]
                assert execution["step"] == 2
                assert execution["destination"]["kind"] == "on_top"
        if scenario == "global cap":
            assert all(step["constraints"]["max_transport_height_m"] == .34 for step in deliveries)
            assert all(item["max_transport_height_m"] <= .34 for item in outcomes)
