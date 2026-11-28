from dataclasses import dataclass
from typing import Annotated, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .destinations import DestinationError, Placement, ResolvedDestination, resolve
from .robot import Vec3
from .simulation import MOVABLE_OBJECTS, Simulation, vec3
from .spatial import visibility_path

GRIPPER_GEOMS = ("palm", "left_jaw", "right_jaw")
Movable = Literal["blue_box", "fragile_object"]
ContactTarget = Annotated[str, Field(pattern=r"^(blue_box|fragile_object|wall|obstacle_[a-f0-9]{12})$")]


class PhysicalConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    avoid_contact: tuple[ContactTarget, ...] = ()
    avoid_all_obstacles: bool = False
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
    destination: Literal["destination"] | Placement = "destination"
    constraints: PhysicalConstraints = Field(default_factory=PhysicalConstraints)

    def validate_task(self) -> None:
        limits = self.constraints.protected_displacement_m
        if any(limit < 0 for limit in limits.values()):
            raise ValueError("Protected displacement limits must be nonnegative.")
        if self.target in self.constraints.avoid_contact or self.target in limits:
            raise ValueError("The delivery target cannot also be a protected object.")
        if isinstance(self.destination, Placement):
            if self.target in self.destination.references:
                raise ValueError("The destination cannot refer to the payload itself.")
            if self.destination.kind == "on_top" and (
                self.constraints.avoid_all_obstacles
                or self.destination.references[0] in self.constraints.avoid_contact
            ):
                raise ValueError("Stacking requires touching the support, which this contract forbids.")


@dataclass(frozen=True)
class Stage:
    name: Literal["approach", "pickup", "grasp", "lift", "transport", "lower", "release", "retreat", "settle"]
    position: Vec3 | None = None


@dataclass(frozen=True)
class Strategy:
    name: str
    stages: tuple[Stage, ...]
    destination: ResolvedDestination | None = None


def candidate_strategies(
    sim: Simulation, request: DeliveryRequest, *, continuing: bool = False, generalized: bool = False,
    destination: ResolvedDestination | None = None,
) -> tuple[Strategy, ...]:
    model, data = sim.model, sim.data
    payload = model.geom(request.target)
    source = data.geom_xpos[payload.id]
    extent = np.abs(data.geom_xmat[payload.id].reshape(3, 3)) @ payload.size
    tool = data.site_xpos[sim.robot.tool_id]
    destination = destination or resolve(sim, request.target, request.destination)[0]
    min_z, max_z = sim.robot.bounds[2]
    table = model.geom("table")
    surface = table.pos[2] + table.size[2]
    palm = model.geom("palm")
    jaw = model.geom("left_jaw")
    if not continuing:
        jaw_travel = model.joint("left_jaw").range[1]
        jaw_opening = 2 * (model.body("left_jaw").pos[1] - jaw.size[1])
        if not jaw_opening - 2 * jaw_travel + .003 < 2 * extent[1] < jaw_opening - .004:
            raise DestinationError("The payload is outside the jaw opening or closing range.")
    # Clear both the transported box and the gripper, including servo tracking margin.
    pickup_z = max(min_z + .004, float(source[2]) + .003,
                   float(source[2] + extent[2] + .004 - (palm.pos[2] - palm.size[2])))
    offset = source - tool if continuing else np.array((0, 0, source[2] - pickup_z))
    lower_extent = max(extent[2] - offset[2], jaw.size[2])
    lateral_extent = max(extent[1] + abs(offset[1]), palm.size[1])
    axial_extent = max(extent[0] + abs(offset[0]), palm.size[0])
    stacked = destination.support != "table"
    lower = float(max(destination.surface_z + lower_extent + (.007 if stacked else .025), min_z))
    carry = float(max(lower, tool[2] if continuing else pickup_z + .022))
    if stacked:
        carry = max(carry, lower + .026)
    elif not continuing:
        lower = carry
    names = [name for name in MOVABLE_OBJECTS if name != request.target]
    if sim.config.wall_enabled:
        names.append("wall")
    names.extend(obstacle.id for obstacle in sim.config.obstacles)

    obstacles = []
    for name in names:
        geom = model.geom(name)
        size = geom.size
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            size = np.array((size[0], size[0], size[1]))
        half = np.abs(data.geom_xmat[geom.id].reshape(3, 3)) @ size
        center = data.geom_xpos[geom.id]
        obstacles.append((center - half, center + half))

    # Consider obstacles whose inflated footprints enter the direct XY corridor.
    start_xy = tool[:2] if continuing else source[:2]
    goal_xy = np.asarray(destination.center_xy) - offset[:2]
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

    def make(
        name: str, height: float, route: tuple[Vec3, ...] = (), ingress=0.0,
        approach_route: tuple[Vec3, ...] | None = None,
    ) -> Strategy:
        staging_x = float(np.clip(source[0] + ingress, *sim.robot.bounds[0]))
        approach = (
            Stage("approach", (float(tool[0]), float(tool[1]), approach_z)),
            *(Stage("approach", point) for point in (
                ((staging_x, float(source[1]), approach_z),) if approach_route is None else approach_route
            )),
            Stage("approach", (float(source[0]), float(source[1]), approach_z)),
            Stage("pickup", pickup),
            Stage("grasp"),
        )
        prefix = () if continuing else approach
        first_stage = "transport" if continuing else "lift"
        release = (
            Stage("release"),
            Stage("retreat", (float(goal_xy[0]), float(goal_xy[1]), min(float(max_z), lower + .11))),
            Stage("settle"),
        ) if stacked else (Stage("release"),)
        return Strategy(name, prefix + (
            Stage(first_stage, (float(start_xy[0]), float(start_xy[1]), height)),
            *(Stage("transport", point) for point in route),
            Stage("transport", (float(goal_xy[0]), float(goal_xy[1]), height)),
            Stage("lower", (float(goal_xy[0]), float(goal_xy[1]), lower)),
        ) + release, destination)

    if generalized:
        top_extent = float(extent[2] + offset[2])
        ceiling = request.constraints.max_transport_height_m
        upper = float(max_z) if ceiling is None else min(float(max_z), ceiling - top_extent - .004)
        if carry > upper:
            return ()
        approach_route = ()
        if not continuing:
            approach_margin = np.array((max(palm.size[0], jaw.size[0]), palm.size[1])) + .017
            approach_rectangles = [
                (tuple(low[:2] - approach_margin), tuple(high[:2] + approach_margin))
                for low, high in obstacles if high[2] + jaw.size[2] + .006 >= approach_z
            ]
            approach_line = visibility_path(tuple(tool[:2]), tuple(source[:2]), approach_rectangles,
                                            sim.robot.bounds[:2])
            if not approach_line:
                return ()
            approach_route = tuple((float(x), float(y), approach_z) for x, y in approach_line[1:-1])
        heights = {carry}
        heights.update(float(high[2] + lower_extent + .022) for _, high in obstacles)
        heights = sorted(height for height in heights if carry <= height <= upper)
        footprint = np.array((axial_extent, lateral_extent))
        routes = []
        seen = set()
        for margin, bias in ((.017, 0.), (.027, 0.), (.020, -.30), (.020, .30)):
            for height in heights:
                rectangles = [
                    (tuple(low[:2] - footprint - margin), tuple(high[:2] + footprint + margin))
                    for low, high in obstacles if high[2] + lower_extent + .006 >= height
                ]
                line = visibility_path(tuple(start_xy), tuple(goal_xy), rectangles, sim.robot.bounds[:2],
                                       turn_bias=bias)
                points = tuple((float(x), float(y), height) for x, y in line[1:-1])
                # A direct first-height route has already been simulated in the fast stage.
                if not line or (not points and height == carry):
                    continue
                signature = height, points
                if signature not in seen:
                    seen.add(signature)
                    routes.append(make(f"Spatial route {len(routes) + 1}", height, points,
                                       approach_route=approach_route))
                    if len(routes) >= 6:
                        return tuple(routes)
        return tuple(routes)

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
