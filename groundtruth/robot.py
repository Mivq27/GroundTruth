from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class ControllerState:
    target: Vec3
    jaws_closed: bool


class RobotAdapter(Protocol):
    """Cartesian tool-center commands in world meters."""

    def move(self, position: Vec3) -> None: ...
    def grasp(self) -> None: ...
    def release(self) -> None: ...
    def stop(self) -> None: ...
    def reset(self) -> None: ...
    def advance(self, timestep: float) -> None: ...
    def capture(self) -> ControllerState: ...
    def restore(self, state: ControllerState) -> None: ...


class CartesianRobot:
    speed = 0.42  # meters per second

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.data = data
        axes = [model.joint(name) for name in ("x", "y", "z")]
        self.axis_positions = [int(joint.qposadr[0]) for joint in axes]
        self.axis_controls = [model.actuator(name).id for name in ("x", "y", "z")]
        self.jaw_controls = [model.actuator(name).id for name in ("left_jaw", "right_jaw")]
        self.bounds = np.array([joint.range for joint in axes])
        self.tool_id = model.site("tool_center").id
        self.reset()

    def reset(self) -> None:
        self.target = self.data.ctrl[self.axis_controls].copy()
        self.jaws_closed = False

    def move(self, position: Vec3) -> None:
        target = np.asarray(position, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("Enter three finite Cartesian coordinates.")
        if np.any(target < self.bounds[:, 0]) or np.any(target > self.bounds[:, 1]):
            raise ValueError("Target lies outside the robot travel limits.")
        self.target = target

    def grasp(self) -> None:
        self.data.ctrl[self.jaw_controls] = 0.036
        self.jaws_closed = True

    def release(self) -> None:
        self.data.ctrl[self.jaw_controls] = 0
        self.jaws_closed = False

    def stop(self) -> None:
        self.target = np.clip(self.data.qpos[self.axis_positions], *self.bounds.T)
        self.data.ctrl[self.axis_controls] = self.target

    def capture(self) -> ControllerState:
        x, y, z = self.target
        return ControllerState((float(x), float(y), float(z)), self.jaws_closed)

    def restore(self, state: ControllerState) -> None:
        self.move(state.target)
        self.jaws_closed = state.jaws_closed

    def advance(self, timestep: float) -> None:
        setpoint = self.data.ctrl[self.axis_controls]
        delta = self.target - setpoint
        distance = np.linalg.norm(delta)
        step = self.speed * timestep
        self.data.ctrl[self.axis_controls] = (
            self.target if distance <= step else setpoint + delta * (step / distance)
        )
