import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .destinations import Placement
from .planning import DeliveryRequest, PhysicalConstraints
from .world import SceneObject, WorldState


class ContractError(ValueError):
    """The text cannot be compiled into a complete physical contract."""


ClauseKind = Literal[
    "deliver", "avoid_contact", "allow_contact", "height", "remove_height",
    "tilt", "restore_default_tilt", "displacement", "remove_displacement",
    "prefer_shortest", "prefer_fastest", "stop_if_no_plan", "fresh_if_stale",
    "avoid_obstacles", "replan_if_blocked",
    "unknown_object", "ambiguous", "unsupported", "contradictory",
]


class Clause(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ClauseKind
    quote: str = Field(min_length=1, max_length=1000)
    normalized: str | None = Field(default=None, max_length=180)


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clauses: list[Clause] = Field(min_length=1, max_length=20)


class ConditionalRules(BaseModel):
    model_config = ConfigDict(frozen=True)
    on_no_valid_strategy: Literal["stop_and_notify"] = "stop_and_notify"
    on_stale_plan: Literal["require_fresh_prediction"] = "require_fresh_prediction"
    on_obstacle_change: Literal["bounded_replan"] = "bounded_replan"


class PhysicalContract(BaseModel):
    model_config = ConfigDict(frozen=True)
    delivery: DeliveryRequest
    conditional_rules: ConditionalRules = Field(default_factory=ConditionalRules)
    next_deliveries: tuple[DeliveryRequest, ...] = ()
    mission_displacement_m: dict[str, float] = Field(default_factory=dict)


ALIASES = {
    "blue_box": ("blue box", "blue object", "blue thing", "caja azul", "boîte bleue", "bleu", "azul", "blue"),
    "fragile_object": ("red object", "red box", "fragile object", "fragile box", "caja roja", "roja", "boîte rouge", "rouge", "red"),
    "destination": ("green area", "green zone", "green square", "green destination", "destination zone",
                    "destination", "zona verde", "zone verte", "vert", "verde", "green"),
    "wall": ("wall", "barrier", "obstacle", "walls", "muros", "murs"),
}
ISSUES = {
    "unknown_object": "This references an object or destination unavailable in the workspace",
    "ambiguous": "This instruction needs clarification",
    "unsupported": "The current physical engine cannot enforce this instruction",
    "contradictory": "The instruction contains conflicting requirements",
}
FILLER = {"actually", "please", "and", "also", "then", "but"}
ARTICLE = r"(?:the |a |an )?"
NUMBER = r"(?P<number>-?(?:\d+(?:\.\d+)?|\.\d+))"
UNIT = r"(?P<unit>millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|mm|cm|m|degrees?|deg|°)"
QUANTITY = NUMBER + r"\s*" + UNIT
UPPER = r"(?:above|over|more than|beyond|greater than|past)"
MAX = r"(?:to|at|at most|of|is|under|below|no more than|<=)"
OBJ = r"(?P<object>[\w -]+?)"
HEIGHT_MAX = r"(?P<comparison>at most|no more than|less than|to|at|of|is|under|below|<=|<)"
HEIGHT_COMPARISON = r"(?P<comparison>above|over|higher than|more than|beyond|greater than|past)"
HEIGHT_PATTERNS = (
    (
        rf"(?:without (?:lifting|raising)|(?:do not|don't|never) (?:lift|raise)) "
        rf"{ARTICLE}{OBJ} {HEIGHT_COMPARISON}\s*{QUANTITY}"
    ),
    (
        rf"(?:keep|limit|cap|set) {ARTICLE}(?:max(?:imum)? )?(?:payload |transport )?height "
        rf"{HEIGHT_MAX}\s*{QUANTITY}"
    ),
    rf"keep {ARTICLE}{OBJ} (?P<comparison>at most|no more than|less than|under|below|<=|<)\s*{QUANTITY}",
    rf"{ARTICLE}(?:max(?:imum)? )?(?:payload |transport )?height(?: {HEIGHT_MAX})?\s*{QUANTITY}",
)
CONTACT_PATTERN = (
    rf"(?:(?:do not|don't|never|without) (?:touch(?:ing)?|hit(?:ting)?|contact(?:ing)?|"
    rf"collid(?:e|ing) with)|avoid(?: contact with)?) {ARTICLE}{OBJ}"
)
LIMITS = {
    "tilt": (
        rf"(?:without tilting (?:it|the payload) {UPPER}|"
        rf"(?:do not|don't|never) tilt (?:it|the payload) {UPPER}|"
        rf"(?:keep|limit|cap|set) {ARTICLE}(?:max(?:imum)? )?(?:object |payload )?tilt {MAX}|"
        rf"(?:max(?:imum)? )?(?:object |payload )?tilt(?: {MAX})?)\s*{QUANTITY}"
    ),
}
PATTERNS = {
    "remove_height": r"(?:remove|clear|drop|lift) (?:the |any )?(?:maximum |payload |transport )*height (?:limit|restriction|constraint)",
    "restore_default_tilt": r"(?:restore|use|reset to) the default tilt limit",
    "prefer_shortest": r"(?:(?:choose|take|prefer|use|pick|select) )?(?:the )?shortest(?: valid)? (?:path|route|trajectory|strategy)",
    "prefer_fastest": r"(?:(?:choose|take|prefer|use|pick|select) )?(?:the )?fastest(?: valid)? (?:path|route|trajectory|strategy)",
    "stop_if_no_plan": r"(?:if no valid (?:strategy|plan|route|path) (?:is found|exists),? (?:stop and (?:notify|tell|alert)(?: me)?)|"
                       r"stop and (?:notify|tell|alert)(?: me)? if no valid (?:strategy|plan|route|path) (?:is found|exists))",
    "fresh_if_stale": r"if the (?:workspace|world|environment) changes before execution,? (?:require|request|ask for) (?:a )?(?:fresh|new) prediction",
    "avoid_obstacles": r"avoid all obstacles",
    "replan_if_blocked": r"replan if an obstacle blocks the route",
}


def available_references(world: WorldState, obstacles: tuple[SceneObject, ...] = ()) -> dict[str, tuple[str, ...]]:
    names = [obj.name for obj in world.objects] + [world.destination.name]
    if world.wall is not None:
        names.append(world.wall.name)
    refs = {name: (name, *ALIASES[name]) for name in names}
    refs.update({item.id: (item.id, item.name.lower()) for item in obstacles})
    for kind, aliases in {
        "box": ("box obstacle", "caja obstáculo", "boîte obstacle"),
        "wall": ("wall", "mur", "muro"),
        "cylinder": ("cylinder", "cylindre", "cilindro"),
    }.items():
        matches = [item for item in obstacles if item.kind == kind]
        if len(matches) == 1 and not (kind == "wall" and world.wall is not None):
            refs[matches[0].id] += aliases
    if any(obj.position[0] < 0 < world.destination.position[0] for obj in world.objects):
        refs["destination"] += ("other side",)
    return refs


def normalize_quantity(value: str, unit: str, angular: bool = False) -> float:
    angle = unit in {"degree", "degrees", "deg", "°"}
    if angle != angular:
        raise ContractError("Use degrees for tilt and meters, centimeters or millimeters for distance.")
    exponent = -3 if unit.startswith("milli") or unit == "mm" else -2 if unit.startswith("centi") or unit == "cm" else 0
    number = float(Decimal(value).scaleb(exponent))
    if number < 0:
        raise ContractError("Physical limits must be nonnegative.")
    return number


def ground(ref: str, inventory: dict[str, tuple[str, ...]], allowed, prior: str | None = None) -> str:
    name = re.sub(r"^(?:the|a|an) ", "", ref.strip())
    if name in {"it", "the payload", "payload"} and prior in allowed and prior in inventory:
        return prior
    matches = [key for key, aliases in inventory.items() if key in allowed and name in aliases]
    if len(matches) != 1:
        raise ContractError(f"Unknown or ambiguous workspace reference: {ref!r}.")
    return matches[0]


def quantity_match(kind: str, quote: str):
    if kind == "height":
        return next((match for pattern in HEIGHT_PATTERNS if (match := re.fullmatch(pattern, quote))), None)
    if kind != "displacement":
        return re.fullmatch(LIMITS[kind], quote)
    patterns = (
        rf"(?:do not|don't|never) (?:move|displace) {ARTICLE}{OBJ} {UPPER} {QUANTITY}",
        rf"(?:limit|cap|set) {ARTICLE}(?:max(?:imum)? )?displacement of {ARTICLE}{OBJ} {MAX} {QUANTITY}",
    )
    return next((match for pattern in patterns if (match := re.fullmatch(pattern, quote))), None)


def split_compound_clauses(interpretation: Interpretation) -> list[Clause]:
    """Separate grouped delivery and constraint clauses whose wording can be verified."""
    standalone = {clean(clause.quote).strip(" .!?;,") for clause in interpretation.clauses}
    clauses = []
    for clause in interpretation.clauses:
        quote = clean(clause.quote).strip(" .!?;,")
        parts = re.split(r"\s+(?=without\b)", quote, maxsplit=1) if clause.kind == "deliver" else [quote]
        if len(parts) == 1:
            clauses.append(clause)
            continue
        objective, suffix = parts
        kind = next((rule for rule in ("height", "tilt") if quantity_match(rule, suffix)), None)
        if kind is None and re.match(r"without (?:touching|hitting|contacting|colliding with) ", suffix):
            kind = "avoid_contact"
        if kind:
            clauses.append(Clause(kind="deliver", quote=objective))
            if suffix not in standalone:
                clauses.append(Clause(kind=kind, quote=suffix))
        else:
            clauses.append(clause)
    separated = []
    for clause in clauses:
        parts = re.split(r"\s+and\s+|;\s*", clean(clause.quote).strip(" .!?;,"))
        kinds = [
            "height" if quantity_match("height", part) else
            "avoid_contact" if re.fullmatch(CONTACT_PATTERN, part) else None
            for part in parts
        ]
        if clause.kind not in ISSUES and len(parts) > 1 and all(kinds):
            separated.extend(
                Clause(kind=kind, quote=part) for kind, part in zip(kinds, parts, strict=True)
                if part not in standalone
            )
        else:
            separated.append(clause)
    return separated


def compile_contract(
    instruction: str,
    interpretation: Interpretation,
    inventory: dict[str, tuple[str, ...]],
    previous: PhysicalContract | None = None,
) -> PhysicalContract:
    text = clean(instruction)
    remaining = list(text)
    changes: dict[tuple[str, str | None], str | float | bool | None] = {}
    height_refs = []
    settings = previous.delivery.constraints.model_dump() if previous else PhysicalConstraints().model_dump()
    target = previous.delivery.target if previous else None
    destination = previous.delivery.destination if previous else None
    movable = set(inventory) & {"blue_box", "fragile_object"}

    def record(field: str, value: str | float | bool | None, object_id: str | None = None) -> None:
        key = field, object_id
        if key in changes and changes[key] != value:
            raise ContractError(f"Conflicting instructions for {field.replace('_', ' ')} in the same edit.")
        changes[key] = value

    for clause in split_compound_clauses(interpretation):
        kind, quote = clause.kind, clean(clause.quote).strip(" .!?;,")
        if not quote:
            raise ContractError("The interpreter returned an empty instruction clause.")
        match = re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", "".join(remaining))
        if not match:
            raise ContractError("The interpreter returned a clause that is missing or overlaps another clause.")
        remaining[match.start():match.end()] = " " * len(quote)
        quote = re.sub(r"^(?:actually|please|also|and|then|but)[ ,]+", "", quote)
        if kind in ISSUES:
            raise ContractError(f"{ISSUES[kind]}: {quote!r}.")
        # A complete, recognized limit takes its meaning from the user's wording.
        # In particular, "don't lift above" sets a cap and cannot remove one.
        limit_kind = next(
            (rule for rule in ("height", "tilt", "displacement") if quantity_match(rule, quote)),
            None,
        )
        if limit_kind is not None:
            kind = limit_kind
        if kind == "deliver":
            objective = re.fullmatch(
                rf"(?:move|carry|transport|deliver|put|place|(?:pick up and move)) {ARTICLE}{OBJ} "
                r"(?:into|to|in|onto|inside) (?P<destination>[\w -]+)", quote,
            )
            if objective:
                record("target", ground(objective["object"], inventory, movable, target))
                record("destination", ground(objective["destination"], inventory, {"destination"}))
                continue
        elif kind in {"avoid_contact", "allow_contact", "remove_displacement"}:
            patterns = {
                "avoid_contact": CONTACT_PATTERN,
                "allow_contact": rf"remove the contact restriction for {ARTICLE}{OBJ}",
                "remove_displacement": rf"(?:remove|clear) the displacement (?:limit|restriction) (?:for|on) {ARTICLE}{OBJ}",
            }
            ref = re.fullmatch(patterns[kind], quote)
            if ref:
                allowed = movable if kind == "remove_displacement" else set(inventory) - {"destination"}
                obj = ground(ref["object"], inventory, allowed)
                if kind == "remove_displacement":
                    record("protected_displacement_m", None, obj)
                else:
                    record("avoid_contact", "add" if kind == "avoid_contact" else "remove", obj)
                continue
        elif kind in LIMITS or kind in {"height", "displacement"}:
            limit = quantity_match(kind, quote)
            if limit:
                value = normalize_quantity(limit["number"], limit["unit"], angular=kind == "tilt")
                if kind == "displacement":
                    obj = ground(limit["object"], inventory, movable)
                    record("protected_displacement_m", value, obj)
                elif kind == "height":
                    ref = limit.groupdict().get("object")
                    if ref not in (None, "it", "payload", "box"):
                        height_refs.append(ref)
                    record("max_transport_height_m", value)
                    record("transport_height_inclusive", limit["comparison"] not in {"under", "below", "less than", "<"})
                else:
                    record("max_tilt_deg", value)
                continue
        elif kind in PATTERNS and re.fullmatch(PATTERNS[kind], quote):
            if kind == "remove_height":
                record("max_transport_height_m", None)
                record("transport_height_inclusive", True)
            elif kind == "restore_default_tilt":
                record("max_tilt_deg", PhysicalConstraints().max_tilt_deg)
            elif kind in {"prefer_shortest", "prefer_fastest"}:
                record("prefer_shorter", "yes" if kind == "prefer_shortest" else "no")
            elif kind == "avoid_obstacles":
                record("avoid_all_obstacles", True)
            continue

        raise ContractError(f"Could not verify the meaning of {quote!r}. Rephrase it as a supported rule.")

    leftover = [word for word in re.findall(r"[\w°]+", "".join(remaining)) if word not in FILLER]
    if leftover:
        raise ContractError(f"Part of the instruction was left unvalidated: {' '.join(leftover)!r}.")
    contacts = set(settings["avoid_contact"])
    for (field, obj), value in changes.items():
        if field == "target":
            target = value
        elif field == "destination":
            destination = value
        elif field == "avoid_contact":
            contacts.add(obj) if value == "add" else contacts.discard(obj)
        elif field == "protected_displacement_m":
            if value is None:
                settings[field].pop(obj, None)
            else:
                settings[field][obj] = value
        else:
            settings[field] = value == "yes" if field == "prefer_shorter" else value

    if target is None or destination is None:
        raise ContractError("Specify both a target object and a destination for the mission.")
    destination_present = (set(destination.references) <= inventory.keys()
                           if isinstance(destination, Placement) else destination in inventory)
    if target not in movable or not destination_present:
        raise ContractError("The mission objective is no longer available in the workspace.")
    for ref in height_refs:
        if ground(ref, inventory, movable, target) != target:
            raise ContractError("A payload height limit must refer to the delivery target.")
    if (contacts | settings["protected_displacement_m"].keys()) - inventory.keys():
        raise ContractError("A protected object or obstacle is no longer available in the workspace.")
    settings["avoid_contact"] = tuple(sorted(contacts))
    try:
        delivery = DeliveryRequest(target=target, destination=destination, constraints=settings)
        delivery.validate_task()
    except ValueError as error:
        raise ContractError("The physical constraints conflict or are outside supported bounds. "
                            "The payload cannot also be a protected object, and tilt must be 0–180 degrees.") from error
    return PhysicalContract(delivery=delivery)


def clean(text: str) -> str:
    return " ".join(text.replace("’", "'").lower().split())
