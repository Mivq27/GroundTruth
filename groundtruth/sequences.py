"""Compile ordered source clauses without trusting a model to assign scope or order."""

import re

from .contracts import ContractError, Interpretation, PhysicalContract, clean
from .planning import PhysicalConstraints
from .semantics import has_motion, recover_evidence, verify_interpretation

TRANSITION = re.compile(
    r"[\s,;.!]+(?:and\s+)?(?:after\s+that|then|after|next|finally)[,:]?\s+"
    r"(?=(?:please\s+)?(?:move|put|place|stack|carry|take|bring|deliver|transport|get)\b)"
)
SHARED = re.compile(
    r"\b(?:for both (?:moves|steps|objectives|deliveries)|for (?:all|each) (?:moves|steps|objectives|deliveries)"
    r"|throughout(?: the (?:entire )?mission)?|for the (?:entire|whole) mission)\b"
)
EACH_PAYLOAD = re.compile(r"\b(?:both (?:payloads|boxes)|each (?:payload|box))\b")


def _conditions(local: PhysicalConstraints, shared: PhysicalConstraints) -> PhysicalConstraints:
    heights = [(item.max_transport_height_m, item.transport_height_inclusive)
               for item in (local, shared) if item.max_transport_height_m is not None]
    height, inclusive = min(heights, default=(None, True))
    displacements = dict(shared.protected_displacement_m)
    for name, limit in local.protected_displacement_m.items():
        displacements[name] = min(displacements.get(name, limit), limit)
    return PhysicalConstraints(
        avoid_contact=tuple(sorted(set(local.avoid_contact) | set(shared.avoid_contact))),
        avoid_all_obstacles=local.avoid_all_obstacles or shared.avoid_all_obstacles,
        max_transport_height_m=height, transport_height_inclusive=inclusive,
        max_tilt_deg=min(local.max_tilt_deg, shared.max_tilt_deg),
        protected_displacement_m=displacements,
        prefer_shorter=local.prefer_shorter and shared.prefer_shorter,
    )


def compile_mission(instruction, interpretation, inventory, previous=None) -> PhysicalContract:
    parts = TRANSITION.split(clean(instruction))
    if len(parts) == 1:
        if previous and previous.next_deliveries:
            raise ContractError("Start a new mission to revise a sequence. Include every step and restriction.")
        recovered = recover_evidence(instruction)
        if recovered and sum(item.kind == "deliver" for item in recovered.clauses) > 1:
            raise ContractError("Use 'then' to specify the order of the deliveries.")
        return verify_interpretation(instruction, interpretation, inventory, previous)
    if previous is not None:
        raise ContractError("Start a new mission to replace an existing mission with a sequence.")
    if len(parts) > 5:
        raise ContractError("A mission can contain up to five steps.")

    shared_rules = []
    steps = []
    for part in parts:
        sentences = re.split(r"[.;!?](?=\s+[a-z])\s+", part)
        local = []
        for sentence in sentences:
            if SHARED.search(sentence) or EACH_PAYLOAD.search(sentence):
                rule = EACH_PAYLOAD.sub("the payload", SHARED.sub("", sentence)).strip(" ,.;:!?")
                if not rule or has_motion(rule):
                    raise ContractError("State shared restrictions as a separate sentence.")
                shared_rules.append(rule)
            else:
                local.append(sentence)
        steps.append(". ".join(local))

    def checked(text, references, prior=None):
        clauses = [item for item in interpretation.clauses
                   if clean(item.quote).strip(" .!?;,") in text]
        extracted = Interpretation(clauses=clauses) if clauses else recover_evidence(text)
        if extracted is None:
            raise ContractError("State each delivery and restriction explicitly.")
        return verify_interpretation(text, extracted, references, prior)

    deliveries = []
    for step in steps:
        count = sum(
            clause.kind == "deliver" for clause in (
                recover_evidence(step) or interpretation
            ).clauses if clean(clause.quote).strip(" .!?;,") in step
        )
        if not has_motion(step) or count != 1:
            raise ContractError("Each queued step must specify one delivery.")
        references = dict(inventory)
        if deliveries and deliveries[-1].destination == "destination":
            references["destination"] = (*references["destination"], "there")
        prior = PhysicalContract(delivery=deliveries[-1].model_copy(
            update={"constraints": PhysicalConstraints()},
        )) if deliveries else None
        # Use prior objects for reference resolution while compiling each step's own rules.
        delivery = checked(step, references, prior).delivery
        deliveries.append(delivery)

    mission_displacement = {}
    if shared_rules:
        shared = ". ".join(shared_rules)
        for index, delivery in enumerate(deliveries):
            baseline = PhysicalContract(delivery=delivery.model_copy(update={"constraints": PhysicalConstraints()}))
            common = checked(shared, inventory, baseline).delivery.constraints
            mission_displacement = common.protected_displacement_m
            merged = delivery.model_copy(update={"constraints": _conditions(delivery.constraints, common)})
            try:
                merged.validate_task()
            except ValueError as error:
                raise ContractError(str(error)) from error
            deliveries[index] = merged
    return PhysicalContract(delivery=deliveries[0], next_deliveries=tuple(deliveries[1:]),
                            mission_displacement_m=mission_displacement)
