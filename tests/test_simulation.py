import pytest

from groundtruth.simulation import Simulation
from groundtruth.world import WorkspaceConfig


@pytest.fixture
def sim():
    return Simulation()


def move(sim, x, y, z, seconds=1.1):
    sim.robot.move((x, y, z))
    sim.step(round(seconds / sim.timestep))


def box(sim):
    return sim.world_state().objects[0]


def test_initialization(sim):
    state = sim.world_state()
    assert state.time == 0
    assert state.timestep == 0.002
    assert state.robot.position == pytest.approx((-.45, 0, .34))
    assert state.robot.jaw_opening == pytest.approx(.114)
    assert sim.model.nu == 5
    assert state.wall.dimensions == pytest.approx((.074, .38, .22))


def test_actuator_control_and_stop(sim):
    sim.robot.move((-.12, .2, .29))
    sim.step(100)
    stopped_at = sim.world_state().robot.position
    assert -.45 < stopped_at[0] < -.12
    sim.robot.stop()
    sim.step(400)
    assert sim.world_state().robot.position == pytest.approx(stopped_at, abs=.004)
    move(sim, -.25, .12, .24)
    assert sim.world_state().robot.position == pytest.approx((-.25, .12, .24), abs=.004)
    for invalid in [(1, 0, .2), (0, float("nan"), .2)]:
        with pytest.raises(ValueError):
            sim.robot.move(invalid)


def test_physical_grasp_transport_and_release(sim):
    move(sim, -.45, 0, .045)
    sim.robot.grasp()
    sim.step(200)
    assert sim.world_state().robot.gripping == "blue_box"
    move(sim, -.45, 0, .34)
    assert box(sim).position[2] > .28
    move(sim, .45, 0, .34, seconds=2.5)
    carried = box(sim)
    assert carried.position == pytest.approx((.45, 0, .335), abs=.02)
    assert sim.world_state().robot.gripping == "blue_box"
    move(sim, .45, 0, .10)
    before_release = box(sim).position[2]
    sim.robot.release()
    sim.step(350)
    assert sim.world_state().robot.gripping is None
    assert box(sim).position == pytest.approx((.45, 0, .04), abs=.015)
    assert before_release > box(sim).position[2] + .02


def test_wall_collides_with_direct_motion(sim):
    move(sim, -.45, 0, .12)
    move(sim, .45, 0, .12, seconds=2.5)
    state = sim.world_state()
    assert state.robot.position[0] < 0
    assert any(
        "wall" in (c.geom_a, c.geom_b) and c.normal_force > 1 for c in state.contacts
    )
    open_sim = Simulation(WorkspaceConfig(wall_enabled=False))
    move(open_sim, -.45, 0, .12)
    move(open_sim, .45, 0, .12, seconds=2.5)
    assert open_sim.world_state().wall is None
    assert open_sim.world_state().robot.position[0] == pytest.approx(.45, abs=.005)


def test_reset_and_world_state(sim):
    initial = sim.world_state()
    initial_snapshot = sim.snapshot()
    sim.step(100)
    state = sim.world_state()
    assert state.time == pytest.approx(.2)
    assert [obj.name for obj in state.objects] == ["blue_box", "fragile_object"]
    assert state.objects[0].dimensions == pytest.approx((.08, .08, .08))
    assert state.objects[0].linear_velocity == pytest.approx((0, 0, 0), abs=.001)
    assert state.destination.position[:2] == pytest.approx((.45, 0))
    assert any({c.geom_a, c.geom_b} == {"table", "fragile_object"} for c in state.contacts)
    sim.robot.grasp()
    move(sim, -.2, .12, .21)
    sim.reset()
    assert sim.world_state() == initial
    assert sim.snapshot() == pytest.approx(initial_snapshot)
    assert not initial_snapshot.flags.writeable
