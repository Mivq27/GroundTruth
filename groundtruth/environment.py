from dataclasses import replace

import mujoco
from pydantic import BaseModel, ConfigDict, FiniteFloat

from .planning import GRIPPER_GEOMS
from .simulation import Simulation
from .world import SceneObject


class WallPlacement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    center_xy: tuple[FiniteFloat, FiniteFloat]
    dimensions: tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class EnvironmentEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wall: WallPlacement | None = None
    red_center_xy: tuple[FiniteFloat, FiniteFloat] | None = None


def prepare_edit(
    sim: Simulation, edit: EnvironmentEdit, obstacles: tuple[SceneObject, ...] | None = None,
) -> Simulation | None:
    """Build and validate an edit without mutating the live scene."""
    config = sim.config
    if obstacles is not None:
        config = replace(config, obstacles=obstacles)
    previous = {item.id: item for item in sim.config.obstacles}
    changed = [item for item in config.obstacles if item != previous.get(item.id)]
    for item in changed:
        length, width, height = item.dimensions
        x, y = item.center_xy
        table_x, table_y = sim.model.geom("table").size[:2]
        if min(item.dimensions) < .015 or height > .65:
            raise ValueError("Object dimensions must be at least 0.015 m and height at most 0.65 m.")
        if item.kind == "cylinder" and length != width:
            raise ValueError("A cylinder uses the same diameter along X and Y.")
        if abs(x) + length / 2 > table_x or abs(y) + width / 2 > table_y:
            raise ValueError("The object footprint must fit on the tabletop.")
    wall = edit.wall
    if wall is not None:
        length, width, height = wall.dimensions
        x, y = wall.center_xy
        table_x, table_y = sim.model.geom("table").size[:2]
        if min(length, width, height) < .015 or height > .65:
            raise ValueError("Wall dimensions must be at least 0.015 m and height at most 0.65 m.")
        if abs(x) + length / 2 > table_x or abs(y) + width / 2 > table_y:
            raise ValueError("The wall footprint must fit on the tabletop.")
        config = replace(config, wall_enabled=wall.enabled, wall_center_xy=wall.center_xy,
                         wall_dimensions=wall.dimensions)
    if config == sim.config and edit.red_center_xy is None:
        return None

    replacement = Simulation(config)
    replacement.restore(replace(sim.capture(), config=config))
    model, data = replacement.model, replacement.data
    robot_geoms = (*GRIPPER_GEOMS, "blue_box")
    obstacle_names = tuple(item.id for item in config.obstacles)
    if edit.red_center_xy is not None:
        if replacement.world_state().robot.gripping == "fragile_object":
            raise ValueError("Release the red object before relocating it.")
        red = model.geom("fragile_object")
        x, y = edit.red_center_xy
        table = model.geom("table")
        if any(abs(value) + extent > bound for value, extent, bound in
               zip((x, y), red.size[:2], table.size[:2], strict=True)):
            raise ValueError("The red object's footprint must fit on the tabletop.")
        body = model.body("fragile_object")
        joint = model.joint(int(body.jntadr[0]))
        index, velocity = int(joint.qposadr[0]), int(joint.dofadr[0])
        top = table.pos[2] + table.size[2]
        data.qpos[index:index + 7] = (x, y, top + red.size[2], 1, 0, 0, 0)
        data.qvel[velocity:velocity + 6] = 0
        data.qacc_warmstart[velocity:velocity + 6] = 0
        mujoco.mj_forward(model, data)
        check_clearance(replacement, "fragile_object", (*robot_geoms, *obstacle_names))

    if config.wall_enabled and (edit.wall is not None or edit.red_center_xy is not None):
        check_clearance(replacement, "wall", (*robot_geoms, "fragile_object", *obstacle_names))
    fixed = ("wall",) if config.wall_enabled else ()
    for item in changed:
        others = (*robot_geoms, "fragile_object", *fixed, *obstacle_names)
        check_clearance(replacement, item.id, tuple(name for name in others if name != item.id))
    return replacement


def check_clearance(sim: Simulation, changed: str, others: tuple[str, ...]) -> None:
    edited = sim.model.geom(changed).id
    for name in others:
        other = sim.model.geom(name).id
        margin = .008
        if mujoco.mj_geomDistance(sim.model, sim.data, edited, other, margin, None) < margin:
            raise ValueError(f"{changed.replace('_', ' ').capitalize()} intersects or is too close to {name.replace('_', ' ')}.")
