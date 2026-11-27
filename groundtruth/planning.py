from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .robot import Vec3
from .simulation import MOVABLE_OBJECTS, Simulation, vec3

GRIPPER_GEOMS = ("palm", "left_jaw", "right_jaw")
Movable = Literal["blue_box", "fragile_object"]


class PhysicalConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    avoid_contact: tuple[Literal["blue_box", "fragile_object", "wall"], ...] = ()
    max_tilt_deg: FiniteFloat = Field(default=20, ge=0, le=180)
    max_transport_height_m: FiniteFloat | None = Field(default=None, ge=0)
    transport_height_inclusive: bool = True
    protected_displacement_m: dict[Movable, FiniteFloat] = Field(default_factory=dict)
    prefer_shorter: bool = True

    def violates_transport_height(self, height: float) -> bool:
        ceiling = self.max_transport_height_m
        if ceiling is None:
            return False
        return height > ceiling if self.transport_height_inclusive else height >= ceiling


class DeliveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target: Movable = "blue_box"
    destination: Literal["destination"] = "destination"
    constraints: PhysicalConstraints = Field(default_factory=PhysicalConstraints)

    def validate_task(self) -> None:
        limits = self.constraints.protected_displacement_m
        if any(limit < 0 for limit in limits.values()):
            raise ValueError("Protected displacement limits must be nonnegative.")
        if self.target in self.constraints.avoid_contact or self.target in limits:
            raise ValueError("The delivery target cannot also be a protected object.")


@dataclass(frozen=True)
class Stage:
    name: Literal["approach", "pickup", "grasp", "lift", "transport", "lower", "release"]
    position: Vec3 | None = None


@dataclass(frozen=True)
class Strategy:
    name: str
    stages: tuple[Stage, ...]


def candidate_strategies(
    sim: Simulation, request: DeliveryRequest, *, continuing: bool = False,
) -> tuple[Strategy, ...]:
    model, data = sim.model, sim.data
    payload = model.geom(request.target)
    source = data.geom_xpos[payload.id]
    extent = np.abs(data.geom_xmat[payload.id].reshape(3, 3)) @ payload.size
    tool = data.site_xpos[sim.robot.tool_id]
    goal = model.site(request.destination).pos
    min_z, max_z = sim.robot.bounds[2]
    table = model.geom("table")
    surface = table.pos[2] + table.size[2]
    palm = model.geom("palm")
    jaw = model.geom("left_jaw")
    # Clear both the transported box and the gripper, including servo tracking margin.
    pickup_z = max(min_z + .004, float(source[2]) + .003)
    offset = source - tool if continuing else np.array((0, 0, source[2] - pickup_z))
    lower_extent = max(extent[2] - offset[2], jaw.size[2])
    lateral_extent = max(extent[1] + abs(offset[1]), palm.size[1])
    axial_extent = max(extent[0] + abs(offset[0]), palm.size[0])
    lower = float(max(surface + lower_extent + .025, min_z))
    carry = float(max(lower, tool[2] if continuing else pickup_z + .022))
    if not continuing:
        lower = carry
    names = [name for name in MOVABLE_OBJECTS if name != request.target]
    if sim.config.wall_enabled:
        names.append("wall")

    obstacles = []
    for name in names:
        geom = model.geom(name)
        half = np.abs(data.geom_xmat[geom.id].reshape(3, 3)) @ geom.size
        center = data.geom_xpos[geom.id]
        obstacles.append((center - half, center + half))

    # Consider obstacles whose inflated footprints enter the direct XY corridor.
    start_xy = tool[:2] if continuing else source[:2]
    goal_xy = goal[:2] - offset[:2]
    relevant = [
        (low, high) for low, high in obstacles
        if intersects_segment(
            start_xy, goal_xy, low[:2] - (axial_extent, lateral_extent),
            high[:2] + (axial_extent, lateral_extent),
        )
    ]
    overhead = max((high[2] for _, high in relevant), default=surface) + lower_extent + .025
    # The approach is unladen, so it can temporarily rise above the transport ceiling.
    approach_z = float(min(max_z, max(tool[2], pickup_z + .105, overhead)))
    pickup = (*vec3(source)[:2], pickup_z)

    def make(name: str, height: float, route: tuple[Vec3, ...] = (), ingress=0.0) -> Strategy:
        staging_x = float(np.clip(source[0] + ingress, *sim.robot.bounds[0]))
        approach = (
            Stage("approach", (float(tool[0]), float(tool[1]), approach_z)),
            Stage("approach", (staging_x, float(source[1]), approach_z)),
            Stage("approach", (float(source[0]), float(source[1]), approach_z)),
            Stage("pickup", pickup),
            Stage("grasp"),
        )
        prefix = () if continuing else approach
        first_stage = "transport" if continuing else "lift"
        return Strategy(name, prefix + (
            Stage(first_stage, (float(start_xy[0]), float(start_xy[1]), height)),
            *(Stage("transport", point) for point in route),
            Stage("transport", (float(goal_xy[0]), float(goal_xy[1]), height)),
            Stage("lower", (float(goal_xy[0]), float(goal_xy[1]), lower)),
            Stage("release"),
        ))

    strategies = [make("Direct", carry)]
    if relevant:
        for name, height in (("Over obstacles", overhead), ("Over obstacles with extra clearance", overhead + .05)):
            if height <= max_z and height > carry:
                strategies.append(make(name, float(height)))

        for direction, label in ((1, "+Y side"), (-1, "-Y side")):
            edge = (max(high[1] for _, high in relevant) if direction > 0
                    else min(low[1] for low, _ in relevant))
            lane = float(edge + direction * (lateral_extent + .025))
            if sim.robot.bounds[1, 0] <= lane <= sim.robot.bounds[1, 1]:
                route = ((float(start_xy[0]), lane, carry), (float(goal_xy[0]), lane, carry))
                strategies.append(make(label, carry, route, direction * (axial_extent + .02)))
    return tuple(strategies)


def intersects_segment(start, end, low, high) -> bool:
    enter, leave = 0.0, 1.0
    for origin, delta, minimum, maximum in zip(start, end - start, low, high, strict=True):
        if abs(delta) < 1e-9:
            if not minimum <= origin <= maximum:
                return False
        else:
            first, last = sorted(((minimum - origin) / delta, (maximum - origin) / delta))
            enter, leave = max(enter, first), min(leave, last)
            if enter > leave:
                return False
    return True
