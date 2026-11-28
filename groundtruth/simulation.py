from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from .robot import CartesianRobot, ControllerState, Vec3
from .world import (
    DEFAULT_WORKSPACE,
    MAX_SCENE_OBJECTS,
    ContactState,
    ObjectState,
    RobotState,
    WorkspaceConfig,
    WorldState,
)

SCENE_PATH = Path(__file__).with_name("workspace.xml")
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
INPUT_SPEC = STATE_SPEC & ~(
    mujoco.mjtState.mjSTATE_TIME
    | mujoco.mjtState.mjSTATE_QPOS
    | mujoco.mjtState.mjSTATE_QVEL
    | mujoco.mjtState.mjSTATE_WARMSTART
)
ZERO: Vec3 = (0.0, 0.0, 0.0)
MOVABLE_OBJECTS = ("blue_box", "fragile_object")


@dataclass(frozen=True)
class SimulationState:
    config: WorkspaceConfig
    integration: np.ndarray
    controller: ControllerState
    qpos: np.ndarray
    qvel: np.ndarray
    inputs: np.ndarray


def vec3(values) -> Vec3:
    x, y, z = values
    return float(x), float(y), float(z)


def load_model(config: WorkspaceConfig) -> mujoco.MjModel:
    scene = ElementTree.parse(SCENE_PATH)
    world = scene.getroot().find("worldbody")
    wall = world.find("geom[@name='wall']")
    if config.wall_enabled:
        length, width, height = config.wall_dimensions
        x, y = config.wall_center_xy
        if not np.all(np.isfinite((x, y, length, width, height))) or min(length, width, height) <= 0:
            raise ValueError("The wall requires a finite center and positive finite dimensions.")
        wall.set("pos", f"{x} {y} {height / 2}")
        wall.set("size", f"{length / 2} {width / 2} {height / 2}")
    else:
        # Keep geom IDs and integration-state layout stable across scene edits.
        wall.set("contype", "0")
        wall.set("conaffinity", "0")
        wall.set("rgba", "0 0 0 0")
    obstacles = {obstacle.slot: obstacle for obstacle in config.obstacles}
    for slot in range(MAX_SCENE_OBJECTS):
        obstacle = obstacles.get(slot)
        if obstacle is None:
            ElementTree.SubElement(world, "geom", {
                "name": f"unused_obstacle_{slot}", "type": "box", "size": ".01 .01 .01",
                "contype": "0", "conaffinity": "0", "rgba": "0 0 0 0", "pos": "0 0 -2",
            })
            continue
        length, width, height = obstacle.dimensions
        x, y = obstacle.center_xy
        cylinder = obstacle.kind == "cylinder"
        ElementTree.SubElement(world, "geom", {
            "name": obstacle.id, "type": "cylinder" if cylinder else "box",
            "size": f"{length / 2} {height / 2}" if cylinder else f"{length / 2} {width / 2} {height / 2}",
            "pos": f"{x} {y} {height / 2}",
            "rgba": {"box": ".41 .58 .70 1", "wall": ".85 .52 .22 1", "cylinder": ".54 .43 .73 1"}[obstacle.kind],
        })
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(scene.getroot(), encoding="unicode"))


class Simulation:
    """A model and its mutable data, accessed exclusively by the calling owner."""

    def __init__(self, config: WorkspaceConfig = DEFAULT_WORKSPACE):
        self.config = config
        self.model = load_model(config)
        self.data = mujoco.MjData(self.model)
        self.timestep = float(self.model.opt.timestep)
        self._home = self.model.key("home").id
        self._wall_enabled = config.wall_enabled
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home)
        mujoco.mj_forward(self.model, self.data)
        self.robot = CartesianRobot(self.model, self.data)
        self._snapshot_size = mujoco.mj_stateSize(self.model, STATE_SPEC)

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home)
        mujoco.mj_forward(self.model, self.data)
        self.robot.reset()

    def adopt_workspace(self, replacement: "Simulation") -> None:
        """Commit a validated workspace replacement on the owning thread."""
        self.config = replacement.config
        self.model, self.data, self.robot = replacement.model, replacement.data, replacement.robot
        self.timestep = replacement.timestep
        self._home = replacement._home
        self._snapshot_size = replacement._snapshot_size
        self._wall_enabled = replacement._wall_enabled

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            self.robot.advance(self.timestep)
            mujoco.mj_step(self.model, self.data)

    def snapshot(self) -> np.ndarray:
        return self._read_state(STATE_SPEC, self._snapshot_size)

    def _read_state(self, spec: int, size: int) -> np.ndarray:
        snapshot = np.empty(size)
        mujoco.mj_getState(self.model, self.data, snapshot, spec)
        snapshot.setflags(write=False)
        return snapshot

    def capture(self) -> SimulationState:
        return SimulationState(
            self.config, self.snapshot(), self.robot.capture(),
            self._read_state(mujoco.mjtState.mjSTATE_QPOS, self.model.nq),
            self._read_state(mujoco.mjtState.mjSTATE_QVEL, self.model.nv),
            self._read_state(INPUT_SPEC, mujoco.mj_stateSize(self.model, INPUT_SPEC)),
        )

    def restore(self, state: SimulationState) -> None:
        if self.config != state.config:
            raise ValueError("The snapshot belongs to a different workspace.")
        mujoco.mj_setState(self.model, self.data, state.integration, STATE_SPEC)
        self.robot.restore(state.controller)
        mujoco.mj_forward(self.model, self.data)
        # Preserve solver warm-start state after refreshing derived fields.
        mujoco.mj_setState(self.model, self.data, state.integration, STATE_SPEC)

    def matches(self, state: SimulationState) -> bool:
        if self.config != state.config or self.robot.capture() != state.controller:
            return False
        delta = np.empty(self.model.nv)
        mujoco.mj_differentiatePos(self.model, delta, 1, state.qpos, self.data.qpos)
        current_inputs = self._read_state(INPUT_SPEC, mujoco.mj_stateSize(self.model, INPUT_SPEC))
        return (
            np.max(np.abs(delta)) <= .003
            and np.max(np.abs(self.data.qvel - state.qvel)) <= .025
            and np.allclose(current_inputs, state.inputs, rtol=0, atol=1e-5)
        )

    def _object_state(self, name: str, movable: bool) -> ObjectState:
        geom = self.model.geom(name)
        velocity = np.zeros(6)
        if movable:
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom.id, velocity, 0
            )
        return ObjectState(
            name, vec3(self.data.geom_xpos[geom.id]), vec3(2 * geom.size),
            vec3(velocity[3:]), vec3(velocity[:3]),
        )

    def world_state(self) -> WorldState:
        # mj_step integrates qpos last. Refresh derived poses, velocities and contact forces.
        mujoco.mj_forward(self.model, self.data)
        contacts = []
        loaded_pairs = set()
        force = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            a, b = (self.model.geom(int(i)).name for i in contact.geom)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            normal = float(force[0])
            contacts.append(ContactState(a, b, vec3(contact.pos), normal))
            if normal > 0.1:
                loaded_pairs.add(frozenset((a, b)))

        gripping = next(
            (
                name for name in MOVABLE_OBJECTS
                if all(frozenset((name, jaw)) in loaded_pairs for jaw in ("left_jaw", "right_jaw"))
            ),
            None,
        )
        left = self.data.geom("left_jaw").xpos[1]
        right = self.data.geom("right_jaw").xpos[1]
        opening = left - right - 2 * self.model.geom("left_jaw").size[1]
        destination = self.model.site("destination")
        return WorldState(
            float(self.data.time), self.timestep,
            RobotState(
                vec3(self.data.site_xpos[self.robot.tool_id]), vec3(self.robot.target),
                self.robot.jaws_closed, float(opening), gripping,
            ),
            tuple(self._object_state(name, True) for name in MOVABLE_OBJECTS),
            ObjectState("destination", vec3(destination.pos), vec3(2 * destination.size), ZERO, ZERO),
            self._object_state("wall", False) if self._wall_enabled else None,
            tuple(contacts),
        )
