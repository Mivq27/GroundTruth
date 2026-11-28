from dataclasses import dataclass

from .robot import Vec3

MAX_SCENE_OBJECTS = 8


@dataclass(frozen=True)
class SceneObject:
    id: str
    name: str
    slot: int
    kind: str
    center_xy: tuple[float, float]
    dimensions: Vec3


@dataclass(frozen=True)
class WorkspaceConfig:
    wall_enabled: bool = True
    wall_center_xy: tuple[float, float] = (0.0, 0.0)
    wall_dimensions: Vec3 = (0.074, 0.38, 0.22)
    obstacles: tuple[SceneObject, ...] = ()


DEFAULT_WORKSPACE = WorkspaceConfig()


@dataclass(frozen=True)
class ObjectState:
    name: str
    position: Vec3
    dimensions: Vec3
    linear_velocity: Vec3
    angular_velocity: Vec3


@dataclass(frozen=True)
class RobotState:
    position: Vec3
    target: Vec3
    jaws_commanded_closed: bool
    jaw_opening: float
    gripping: str | None


@dataclass(frozen=True)
class ContactState:
    geom_a: str
    geom_b: str
    position: Vec3
    normal_force: float


@dataclass(frozen=True)
class WorldState:
    time: float
    timestep: float
    robot: RobotState
    objects: tuple[ObjectState, ...]
    destination: ObjectState
    wall: ObjectState | None
    contacts: tuple[ContactState, ...]
