from dataclasses import dataclass
from math import acos, degrees, dist

import mujoco
import numpy as np

from .destinations import resolve
from .planning import GRIPPER_GEOMS, DeliveryRequest, Strategy
from .robot import Vec3
from .simulation import MOVABLE_OBJECTS, Simulation, vec3

MAX_ROLLOUT_SECONDS = 20


@dataclass(frozen=True)
class Outcome:
    delivered: bool
    reason_code: str | None
    reason: str | None
    final_position: Vec3
    unintended_contacts: tuple[tuple[str, str], ...]
    max_contact_force_n: float
    max_unintended_force_n: float
    protected_displacement_m: dict[str, float]
    max_tilt_deg: float
    max_transport_height_m: float
    duration_s: float
    travel_distance_m: float
    contract_violations: tuple[str, ...] = ()


class StrategyRunner:
    """The same bounded command sequence and monitors drive both kinds of simulation."""

    def __init__(
        self, sim: Simulation, request: DeliveryRequest, strategy: Strategy, *,
        protected_origins: dict[str, Vec3] | None = None, time_budget: float = MAX_ROLLOUT_SECONDS,
        mission_displacement: dict[str, tuple[Vec3, float]] | None = None,
    ):
        self.request = request
        self.strategy = strategy
        self.constraints = request.constraints
        self.data = sim.data
        self.model = sim.model
        self.payload = self.model.geom(request.target).id
        self.gripper = {self.model.geom(name).id for name in GRIPPER_GEOMS}
        self.jaws = self.gripper - {self.model.geom("palm").id}
        self.table = self.model.geom("table").id
        self.goal = strategy.destination or resolve(sim, request.target, request.destination)[0]
        self.support = self._support_id()
        self.avoid = self._avoid_ids()
        origins = protected_origins or {}
        self.protected = {
            self.model.geom(name).id: (
                name, origins.get(name, vec3(self.data.geom_xpos[self.model.geom(name).id])),
                self.constraints.protected_displacement_m.get(name, .01),
            )
            for name in MOVABLE_OBJECTS if name != request.target
        }
        self.mission_protected = tuple(
            (self.model.geom(name).id, (name, origin, limit))
            for name, (origin, limit) in (mission_displacement or {}).items()
        )
        self.displacements = {name: 0.0 for name, _, _ in self.protected.values()}
        self.axes = sim.robot.axis_positions
        self.axis_velocities = [int(self.model.joint(name).dofadr[0]) for name in ("x", "y", "z")]
        self.previous_position = vec3(self.data.qpos[self.axes])
        self.started = float(self.data.time)
        self.time_budget = time_budget
        self.stage_index = -1
        self.stage_started = self.started
        self.deadline = self.started
        self.force = np.empty(6)
        self.contacts: set[tuple[str, str]] = set()
        self.contract_violations: set[str] = set()
        self.peak_force = self.peak_unintended_force = self.peak_tilt = self.peak_height = 0.0
        self.distance = 0.0
        self.no_grip_time = 0.0
        self.stable_time = 0.0
        self.lifted = protected_origins is not None
        self.result: Outcome | None = None

    @property
    def phase(self) -> str:
        return self.strategy.stages[max(0, self.stage_index)].name

    def finish(self, sim: Simulation, code: str | None = None, reason: str | None = None) -> None:
        if code is not None:
            sim.robot.stop()
        self.result = Outcome(
            code is None, code, reason, vec3(self.data.geom_xpos[self.payload]),
            tuple(sorted(self.contacts)), self.peak_force, self.peak_unintended_force,
            self.displacements.copy(), self.peak_tilt, self.peak_height,
            float(self.data.time) - self.started, self.distance, tuple(sorted(self.contract_violations)),
        )

    def rebind(self, sim: Simulation) -> None:
        # Scene edits preserve model indices. Refresh the views into the new model.
        self.model, self.data = sim.model, sim.data
        self.support = self._support_id()
        self.avoid = self._avoid_ids()

    def _avoid_ids(self) -> set[int]:
        return {
            index for name in self.constraints.avoid_contact
            if (index := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        }

    def _support_id(self) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, self.goal.support)

    def resume(self, strategy: Strategy) -> None:
        self.strategy = strategy
        self.goal = strategy.destination or self.goal
        self.support = self._support_id()
        self.stage_index = -1

    def observe_hold(self, sim: Simulation) -> None:
        """Keep the original monitors active while the servo holds its position."""
        self._monitor(sim, require_grip=True)

    def _monitor(self, sim: Simulation, *, require_grip: bool) -> tuple[bool, bool] | None:
        if float(self.data.time) - self.started >= self.time_budget:
            self.finish(sim, "rollout_limit", "The strategy exceeded the physics time limit.")
            return None
        position = vec3(self.data.qpos[self.axes])
        self.distance += dist(position, self.previous_position)
        self.previous_position = position
        violation, gripped, supported = self._observe(sim, position)
        if violation:
            self.finish(sim, *violation)
            return None
        if require_grip:
            self.no_grip_time = 0.0 if gripped else self.no_grip_time + sim.timestep
            if self.no_grip_time > .05:
                self.finish(sim, "payload_lost", f"Bilateral grip was lost during {self.phase}.")
                return None
        return gripped, supported

    def tick(self, sim: Simulation) -> None:
        if self.result is not None:
            return
        if self.stage_index < 0:
            self._next_stage(sim)
            return

        phase = self.phase
        observed = self._monitor(sim, require_grip=phase in ("lift", "transport", "lower"))
        if observed is None:
            return
        gripped, supported = observed
        now = float(self.data.time)
        elapsed = now - self.stage_started
        if phase == "grasp":
            if elapsed >= .25:
                if gripped:
                    self._next_stage(sim)
                else:
                    self.finish(sim, "grasp_failed", "The jaws did not establish bilateral grip.")
        elif phase == "release":
            if elapsed >= .55:
                if not gripped and supported and self._in_destination():
                    if self.stage_index + 1 == len(self.strategy.stages):
                        self.finish(sim)
                    else:
                        self._next_stage(sim)
                else:
                    self.finish(sim, "delivery_failed", "The released object did not settle within the destination.")
        elif phase == "settle":
            self.stable_time = self.stable_time + sim.timestep if supported and self._in_destination() else 0.
            if elapsed >= .40:
                if self.stable_time >= .30:
                    self.finish(sim)
                else:
                    self.finish(sim, "unstable_stack", "The payload or support moved after the gripper retreated.")
        else:
            goal = self.strategy.stages[self.stage_index].position
            setpoint = self.data.ctrl[sim.robot.axis_controls]
            velocity = self.data.qvel[self.axis_velocities]
            if dist(self.previous_position, goal) < .002 and dist(setpoint, goal) < 1e-8 and np.max(np.abs(velocity)) < .025:
                self._next_stage(sim)
            elif now > self.deadline:
                self.finish(sim, "motion_timeout", f"The robot did not reach its {phase} waypoint.")

    def _next_stage(self, sim: Simulation) -> None:
        self.stage_index += 1
        stage = self.strategy.stages[self.stage_index]
        self.stage_started = float(self.data.time)
        if stage.position is not None:
            try:
                sim.robot.move(stage.position)
            except ValueError:
                self.finish(sim, "workspace_limits", f"The {stage.name} waypoint is outside travel limits.")
                return
            self.deadline = self.stage_started + dist(self.previous_position, stage.position) / sim.robot.speed + .8
        elif stage.name == "grasp":
            sim.robot.grasp()
        elif stage.name == "release":
            sim.robot.release()

    def _observe(self, sim: Simulation, position: Vec3):
        phase = self.phase
        jaws_in_contact = set()
        supported = False
        violation = None
        support = self.support
        for index, contact in enumerate(self.data.contact):
            a, b = map(int, contact.geom)
            if not (a == self.payload or b == self.payload or a in self.gripper or b in self.gripper
                    or a in self.avoid or b in self.avoid):
                continue
            mujoco.mj_contactForce(self.model, self.data, index, self.force)
            normal = float(self.force[0])
            if normal <= .02 and contact.dist >= -.0001:
                continue
            magnitude = float(np.linalg.norm(self.force[:3]))
            self.peak_force = max(self.peak_force, magnitude)
            other = b if a == self.payload else a if b == self.payload else None
            is_support = self.table in (a, b) and (other == self.table or a in self.avoid or b in self.avoid)
            allowed = False
            if other in self.jaws and phase not in ("approach", "retreat", "settle"):
                allowed = True
                if normal > .1:
                    jaws_in_contact.add(other)
            elif is_support:
                if other == self.table:
                    supported = support == self.table and (normal > .02 or supported)
                    allowed = (phase in ("approach", "pickup", "grasp")
                               or (phase == "lift" and not self.lifted)
                               or (phase == "release" and support == self.table))
                else:
                    allowed = a not in self.gripper and b not in self.gripper
            elif other == support and other not in self.avoid and phase in ("lower", "release", "retreat", "settle"):
                # Only contact on the selected top face near the intended stack center is support.
                allowed = (
                    abs(contact.pos[2] - self.goal.surface_z) < .012
                    and abs(contact.frame[2]) > .85
                    and dist(self.data.geom_xpos[self.payload][:2], self.goal.center_xy) < .022
                )
                supported = supported or (allowed and normal > .02)

            if not allowed:
                pair = tuple(sorted((self.model.geom(a).name, self.model.geom(b).name)))
                self.contacts.add(pair)
                self.peak_unintended_force = max(self.peak_unintended_force, magnitude)
                forbidden = a in self.avoid or b in self.avoid or self.constraints.avoid_all_obstacles
                code = "forbidden_contact" if forbidden else "collision"
                if code == "forbidden_contact":
                    self.contract_violations.add(code)
                violation = (code, f"{pair[0]} contacted {pair[1]} during {phase}.")

        payload_pos = self.data.geom_xpos[self.payload]
        up = self.data.geom_xmat[self.payload][6:9]
        self.peak_tilt = max(self.peak_tilt, degrees(acos(float(np.clip(up[2], -1, 1)))))
        if phase in ("lift", "transport", "lower", "release"):
            extent_z = float(np.abs(up) @ self.model.geom_size[self.payload])
            height = float(payload_pos[2]) + extent_z
            self.peak_height = max(self.peak_height, height)
            if phase == "lift" and not supported:
                self.lifted |= height - 2 * extent_z > .004
        for geom, (name, initial, limit) in (*self.protected.items(), *self.mission_protected):
            displacement = dist(initial, self.data.geom_xpos[geom])
            self.displacements[name] = max(self.displacements[name], displacement)
            if displacement > limit + 1e-6:
                self.contract_violations.add("protected_displacement")
                violation = violation or ("protected_displacement", f"{name} exceeded its displacement limit.")

        ceiling = self.constraints.max_transport_height_m
        if self.constraints.violates_transport_height(self.peak_height):
            self.contract_violations.add("height_limit")
            relation = "at or below" if self.constraints.transport_height_inclusive else "strictly below"
            violation = violation or ("height_limit", f"The payload must remain {relation} {ceiling:g} m.")
        if self.peak_tilt > self.constraints.max_tilt_deg + 1e-6:
            self.contract_violations.add("tilt_limit")
            violation = violation or ("tilt_limit", "The payload exceeded its tilt limit.")
        if self.goal.support != "table" and (support < 0 or self.data.geom_xmat[support][8] < .996):
            violation = violation or ("unstable_support", "The stack support moved or tilted.")
        if any(value < lo - .002 or value > hi + .002 for value, (lo, hi) in zip(position, sim.robot.bounds, strict=True)):
            violation = violation or ("workspace_limits", "The robot exceeded its Cartesian travel limits.")
        return violation, jaws_in_contact == self.jaws, supported

    def _in_destination(self) -> bool:
        position = self.data.geom_xpos[self.payload]
        rotation = self.data.geom_xmat[self.payload].reshape(3, 3)
        half = np.abs(rotation) @ self.model.geom_size[self.payload]
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, self.payload, velocity, 0)
        center = self.goal.zone_center or self.goal.center_xy
        delta = np.abs(position[:2] - center)
        inside = bool(np.all(delta + half[:2] <= self.goal.zone_half)) if self.goal.zone_half else (
            np.linalg.norm(delta) <= self.goal.tolerance
        )
        settled = np.linalg.norm(velocity[3:]) < .025 and np.linalg.norm(velocity[:3]) < .15
        if self.goal.support == "table":
            return inside and settled
        support = self.support
        if support < 0:
            return False
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, support, velocity, 0)
        return (inside and settled and abs(position[2] - half[2] - self.goal.surface_z) < .012
                and np.linalg.norm(velocity[3:]) < .015 and np.linalg.norm(velocity[:3]) < .10)
