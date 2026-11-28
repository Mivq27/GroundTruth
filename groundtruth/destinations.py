"""Resolve mission destinations in the fixed workspace frame."""

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, FiniteFloat, model_validator

from .simulation import MOVABLE_OBJECTS, Simulation


class Placement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["position", "on_top", "next_to", "front_of", "behind", "between"]
    position: tuple[FiniteFloat, FiniteFloat] | tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    references: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_fields(self):
        count = 0 if self.kind == "position" else 2 if self.kind == "between" else 1
        if len(self.references) != count or len(set(self.references)) != count:
            raise ValueError(f"{self.kind.replace('_', ' ')} needs {count} distinct object references.")
        if (self.position is not None) != (self.kind == "position"):
            raise ValueError("Coordinates are required only for an absolute position.")
        return self


@dataclass(frozen=True)
class ResolvedDestination:
    center_xy: tuple[float, float]
    surface_z: float
    support: str = "table"
    zone_half: tuple[float, float] | None = None
    tolerance: float = .018
    references: tuple[str, ...] = ()
    zone_center: tuple[float, float] | None = None


class DestinationError(ValueError):
    pass


def extent(sim: Simulation, name: str) -> np.ndarray:
    geom = sim.model.geom(name)
    size = geom.size
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        size = np.array((size[0], size[0], size[1]))
    return np.abs(sim.data.geom_xmat[geom.id].reshape(3, 3)) @ size


def resolve(
    sim: Simulation, target: str, destination: Literal["destination"] | Placement, *, reserve_zone: bool = False,
) -> tuple[ResolvedDestination, ...]:
    model, data = sim.model, sim.data
    table = model.geom("table")
    tabletop = float(table.pos[2] + table.size[2])
    if destination == "destination":
        zone = model.site("destination")
        center, half = zone.pos[:2], zone.size[:2]
        payload_half = extent(sim, target)[:2]
        occupied = [(data.geom(name).xpos[:2], extent(sim, name)[:2]) for name in MOVABLE_OBJECTS if name != target]
        occupied.extend((data.geom(item.id).xpos[:2], extent(sim, item.id)[:2]) for item in sim.config.obstacles)
        if sim.config.wall_enabled:
            occupied.append((data.geom("wall").xpos[:2], extent(sim, "wall")[:2]))
        occupied = [(point, size) for point, size in occupied if np.all(np.abs(point - center) < half + size)]
        if not occupied and not reserve_zone:
            return (ResolvedDestination(tuple(center), tabletop, zone_half=tuple(half)),)
        offset = half - payload_half - .006
        points = [center + offset * direction for direction in ((0, 1), (0, -1), (-1, 0), (1, 0))]
        if not reserve_zone:
            points.append(center)
        goals = tuple(
            ResolvedDestination(tuple(point), tabletop, zone_half=tuple(half), zone_center=tuple(center))
            for point in points
            if np.all(point >= sim.robot.bounds[:2, 0]) and np.all(point <= sim.robot.bounds[:2, 1])
            and all(np.any(np.abs(point - other) > payload_half + size + .005) for other, size in occupied)
        )
        if not goals:
            raise DestinationError("The destination has no clear placement for this payload.")
        return goals
    active = {*MOVABLE_OBJECTS, *(item.id for item in sim.config.obstacles)}
    if sim.config.wall_enabled:
        active.add("wall")
    if set(destination.references) - active or target in destination.references:
        raise DestinationError("Choose destination references in the current scene, separate from the payload.")
    names = destination.references
    payload_extent = extent(sim, target)
    references = [(data.geom(name).xpos.copy(), extent(sim, name)) for name in names]
    surface, support = tabletop, "table"
    if destination.kind == "position":
        x, y, *z = destination.position
        if z and abs(z[0] - (tabletop + payload_extent[2])) > .008:
            raise DestinationError("That Z coordinate does not place the payload on the tabletop. Give tabletop X and Y.")
        centers = [(x, y)]
    elif destination.kind == "between":
        centers = [(references[0][0][:2] + references[1][0][:2]) / 2]
    else:
        center, half = references[0]
        if destination.kind == "on_top":
            if data.geom_xmat[model.geom(names[0]).id][8] < .996 or min(half[:2]) < .024:
                raise DestinationError("The support is tilted or too narrow for a stable stack.")
            surface, support = float(center[2] + half[2]), names[0]
            centers = [center[:2]]
        else:
            gap = half[:2] + np.maximum(payload_extent[:2], (.047, .079)) + .027
            directions = {"front_of": ((0, -1),), "behind": ((0, 1),),
                          "next_to": ((-1, 0), (1, 0), (0, -1), (0, 1))}[destination.kind]
            centers = [center[:2] + gap * direction for direction in directions]
            start = data.geom(target).xpos[:2]
            centers.sort(key=lambda point: float(np.linalg.norm(point - start)))
    goals = []
    for point in centers:
        if (np.all(np.abs(point - table.pos[:2]) + payload_extent[:2] <= table.size[:2])
                and np.all(np.asarray(point) >= sim.robot.bounds[:2, 0] + .003)
                and np.all(np.asarray(point) <= sim.robot.bounds[:2, 1] - .003)
                and surface + payload_extent[2] + .045 <= sim.robot.bounds[2, 1]):
            goals.append(ResolvedDestination(tuple(map(float, point)), surface, support,
                                             tolerance=.012 if support != "table" else .018, references=names))
    if not goals:
        raise DestinationError("The destination is outside the robot's supported workspace or release height.")
    return tuple(goals)
