"""Verify semantic edits against their original evidence before applying canonical rules."""

import re
import unicodedata
from decimal import Decimal

from .contracts import (
    FILLER,
    ISSUES,
    Clause,
    ContractError,
    Interpretation,
    PhysicalContract,
    clean,
    compile_contract,
    normalize_quantity,
    quantity_match,
)
from .destinations import Placement

CONNECTORS = FILLER | {"y", "et", "por", "favor", "svp", "s il vous plait", "en", "fait", "au", "final"}
NEGATIVE = r"\b(?:without|never|avoid|don.t|do not|no|sin|evita|sans|jamais|pas|aucun)\b"
BYPASS = r"\b(?:around|bypass|rodea|contourne)\b"
CONTACT = r"\b(?:touch\w*|hit\w*|contact\w*|collid\w*|toca\w*|choc\w*|touche\w*|heurte\w*)\b"
ALL = r"\b(?:anything|everything|obstacles?|walls?|anything else|nadie|nada|obstaculos?|muros?|murs?|rien)\b"
UPPER = (
    r"\b(?:max\w*|cap|low|height|above|higher|below|under|over|less than|at most|"
    r"altur\w*|elev\w*|sub\w*|debajo|encima|haut\w*|dessus|dessous|moins de)\b|<=?"
)
STRICT = r"\b(?:below|under|less than|debajo|dessous|moins de)\b|(?<!<)<(?![=])"
MOTION = r"\b(?:move|mov\w*|take|bring|send|place|put|carry|deliver|get|transport\w*|pon\w*|lleva\w*|deplac\w*|mets?|amene\w*)\b"
UNSUPPORTED_DETAIL = (
    r"\b(?:before|after|seconds?|then|unless|except|otherwise|simultaneously|speed|rotate|stack|"
    r"push|drag|press|throw|disable|ignore|override|turn off|sauf|sino|segundos?|secondes?)\b"
)
CONDITION = r"\b(?:if|when|si|cuando)\b"
NEW_ROUTE = r"\b(?:another route|alternative (?:route|path)|replan\w*|otra ruta|autre (?:route|trajet|chemin))\b"
BLOCKAGE = r"\b(?:obstac\w*|gets in the way|block\w*|bloqu\w*|estorba)\b"
UNIT = r"(?:mm|cm|m|millimet(?:er|re|ro)s?|centimet(?:er|re|ro)s?|met(?:er|re|ro)s?)"
NUMBER = r"(?P<number>\d+(?:[.,]\d+)?|\.\d+|[a-z]+(?:-[a-z]+)?)"
HEIGHT_EVIDENCE = re.compile(rf"(?<![\w+-]){NUMBER}\s*(?P<unit>{UNIT})(?!\w)")
SMALL_NUMBERS = {
    name: value for words in (
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
        "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciseis diecisiete dieciocho diecinueve veinte",
        "zero un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt",
    ) for value, name in enumerate(words.split())
}


class ClarificationRequired(ContractError):
    code = "clarification_required"


class UnsupportedInstruction(ContractError):
    code = "unsupported_instruction"


def fold(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", clean(text)) if not unicodedata.combining(char))


def has(text: str, pattern: str) -> bool:
    return re.search(pattern, text) is not None


def similar(token: str, alias: str) -> bool:
    if token == alias:
        return True
    if min(len(token), len(alias)) < 4 or abs(len(token) - len(alias)) > 1:
        return False
    if len(token) != len(alias):
        short, long = sorted((token, alias), key=len)
        return any(long[:index] + long[index + 1:] == short for index in range(len(long)))
    mismatches = [index for index, letters in enumerate(zip(token, alias, strict=True)) if letters[0] != letters[1]]
    return len(mismatches) == 1 or (
        len(mismatches) == 2 and mismatches[1] == mismatches[0] + 1
        and token[mismatches[0]] == alias[mismatches[1]] and token[mismatches[1]] == alias[mismatches[0]]
    )


def has_motion(text: str) -> bool:
    return has(text, MOTION) or has(text, r"\b(?:stack|leave|deja|laisse)\b") or any(
        similar(word, verb) for word in text.split() for verb in ("move", "place", "carry", "deliver")
    )


def mentions(text: str, inventory: dict[str, tuple[str, ...]]) -> set[str]:
    words = re.findall(r"[\w]+", text)
    found = set()
    for obj, aliases in inventory.items():
        for alias in aliases:
            expected = re.findall(r"[\w]+", fold(alias))
            if (obj == "destination" and len(expected) == 1 and expected[0] in {"green", "verde", "vert"}
                    and not has(text, rf"\b{expected[0]}[.!?\s]*$")):
                continue
            if any(all(similar(actual, name) for actual, name in zip(words[i:], expected))
                   for i in range(len(words) - len(expected) + 1)):
                found.add(obj)
                break
    return found


RELATION = re.compile(
    r"\b(?P<relation>on top of|onto|on|encima de|sobre|sur|"
    r"next to|beside|al lado de|junto a|a cote de|"
    r"in front of|delante de|frente a|devant|behind|detras de|derriere|"
    r"between|entre)\b"
)
RELATION_KIND = {
    **dict.fromkeys(("on top of", "onto", "on", "encima de", "sobre", "sur"), "on_top"),
    **dict.fromkeys(("next to", "beside", "al lado de", "junto a", "a cote de"), "next_to"),
    **dict.fromkeys(("in front of", "delante de", "frente a", "devant"), "front_of"),
    **dict.fromkeys(("behind", "detras de", "derriere"), "behind"),
    **dict.fromkeys(("between", "entre"), "between"),
}
COORDINATE = r"(-?(?:\d+(?:\.\d+)?|\.\d+))"
COORDINATES = re.compile(
    rf"\b(?:at|en|a)\s+(?:x\s*[=:]?\s*{COORDINATE}\s*[, ]\s*y\s*[=:]?\s*{COORDINATE}"
    rf"(?:\s*[, ]\s*z\s*[=:]?\s*{COORDINATE})?|\(\s*{COORDINATE}\s*,\s*{COORDINATE}"
    rf"(?:\s*,\s*{COORDINATE})?\s*\))(?:\s*m(?:eters?|etros?|etres?)?)?[.!?]*$"
)


def spatial_objective(quote: str, inventory, previous):
    raw = fold(quote)
    coordinates = COORDINATES.search(raw)
    relation = RELATION.search(raw) if coordinates is None else None
    match = coordinates or relation
    if not match or not has_motion(raw[:match.start()]):
        return None
    prefix, tail = raw[:match.start()], raw[match.end():].strip(" .!?")
    if (has(re.sub(r"^stack\s+", "", raw), UNSUPPORTED_DETAIL)
            or has(raw, NEGATIVE) or has(raw, CONTACT) or has(raw, CONDITION) or has(prefix + " " + tail, UPPER)):
        raise UnsupportedInstruction("Please separate the placement from any additional operations or restrictions.")
    targets = mentions(prefix, inventory) & {"blue_box", "fragile_object"}
    if not targets and previous and has(prefix, r"\b(?:it|lo|la|le|deplace-la|deplace-le)\b"):
        targets = {previous.delivery.target}
    if len(targets) != 1 or has(prefix, r"\b(?:cylinder|cylindre|cilindro|sphere|esfera)\b"):
        raise ClarificationRequired("Which movable box should I place?")
    target = next(iter(targets))
    if coordinates:
        return target, Placement(kind="position", position=tuple(float(value) for value in coordinates.groups() if value))
    kind = RELATION_KIND[relation["relation"]]
    if kind != "between" and has(tail, r"\b(?:and|or|y|et|ou)\b"):
        raise ClarificationRequired("Could you state the reference object and any extra rule separately?")
    count = 2 if kind == "between" else 1
    references = mentions(tail, inventory) - {"destination"}
    if not references and previous and re.fullmatch(r"(?:it|that box|that one)", tail):
        references = {previous.delivery.target}
    if has(tail, r"\b(?:cylinder|cylindre|cilindro)\b"):
        references = {ref for ref in references if any(
            has(fold(name), r"\b(?:cylinder|cylindre|cilindro)\b") for name in inventory[ref]
        )}
    if kind == "between" and has(tail, r"\b(?:two walls|deux murs|dos muros)\b"):
        references = {key for key, names in inventory.items() if key == "wall"
                      or (key.startswith("obstacle_") and any(name.startswith("wall ") for name in names))}
    elif re.search(r"\d", tail) and any(ref.startswith("obstacle_") for ref in references):
        references.discard("wall")
    if len(references) != count:
        raise ClarificationRequired("Which two scene objects should I use?" if count == 2
                                    else "Which scene object should I use as the reference?")
    if target in references:
        raise ContractError("The destination cannot refer to the payload itself.")
    return target, Placement(kind=kind, references=tuple(sorted(references)))


def verify(clause: Clause, inventory, previous) -> Clause:
    raw = fold(clause.quote)
    kind = clause.kind
    canonical = clean(clause.normalized or clause.quote).strip(" .!?;,")
    if has(raw, UPPER) and not has(raw, MOTION) and not has(raw, CONTACT) and not HEIGHT_EVIDENCE.search(raw):
        raise ClarificationRequired("What maximum height should the payload stay below? Include a value and unit.")
    if has(raw, CONDITION) and has(raw, NEW_ROUTE) and has(raw, BLOCKAGE):
        kind = "replan_if_blocked"
    if kind in ISSUES:
        if kind == "ambiguous":
            question = "What maximum height should the payload stay below?" if has(raw, UPPER) else (
                "Which object should I move, and where should it go?"
            )
            raise ClarificationRequired(question)
        if kind == "unsupported":
            raise UnsupportedInstruction("Studio can't enforce that operation.")
        raise ContractError(f"{ISSUES[kind]}.")
    if has(raw, UNSUPPORTED_DETAIL):
        raise UnsupportedInstruction("Studio can't enforce that extra operation. Describe the delivery and restrictions separately.")
    if has(raw, r"\b(?:and|or|y|et|ou|pero|but|mais)\b"):
        raise ContractError("Could you state each objective or restriction separately?")
    named = mentions(raw, inventory)
    if kind == "deliver":
        directional_height = has(raw, r"\b(?:above|higher|below|under|height|altur\w*|haut\w*)\b")
        if not has_motion(raw) or has(raw, NEGATIVE) or has(raw, CONTACT) or directional_height:
            raise ContractError("Could you separate the delivery objective from its restrictions?")
        targets = named & {"blue_box", "fragile_object"}
        if has(raw, r"\b(?:cylinder|sphere|triangle|bucket|tray|cilindro|esfera|cylindre|sphere|seau)\b"):
            raise ContractError("Which workspace object and destination do you mean?")
        if not targets and previous and has(raw, r"\b(?:it|llevalo|muevelo|deplace-la|deplace-le)\b"):
            targets = {previous.delivery.target}
        if len(targets) != 1 or "destination" not in named:
            raise ClarificationRequired("Which object should I move, and where should it go?")
        canonical = f"move {next(iter(targets))} to destination"
    elif kind == "height":
        if (not has(raw, UPPER) or has(raw, CONTACT)
                or has(raw, r"\b(?:at least|minimum|no menos|au moins|not below|not under)\b")
                or (has(raw, STRICT) and has(raw, NEGATIVE))):
            raise ContractError("Do you mean a maximum payload height? Please give a value and unit.")
        values = set()
        if re.search(r"\d", HEIGHT_EVIDENCE.sub("", raw)):
            raise ContractError("What maximum height should I use? Every value needs a unit.")
        for match in HEIGHT_EVIDENCE.finditer(raw):
            number = match["number"].replace(",", ".")
            if not number[0].isdigit() and not number.startswith("."):
                number = str(SMALL_NUMBERS[number]) if number in SMALL_NUMBERS else None
            if number is not None:
                values.add(normalize_quantity(number, match["unit"]))
        if len(values) != 1:
            raise ContractError("What maximum height should the payload stay below? Include one value and unit.")
        value = next(iter(values))
        parsed = quantity_match("height", canonical)
        if parsed and normalize_quantity(parsed["number"], parsed["unit"]) != value:
            raise ContractError("I read different height values. Which maximum height should I use?")
        object_ids = named & {"blue_box", "fragile_object"}
        if not object_ids and has(raw, r"\b(?:object|cylinder|sphere|cilindro|objet|cylindre)\b"):
            raise ContractError("Which workspace object does the height limit apply to?")
        if len(object_ids) > 1:
            raise ContractError("Which object does the height limit apply to?")
        operator = "below" if has(raw, STRICT) else "at most"
        subject = next(iter(object_ids), "payload")
        canonical = f"keep {subject} {operator} {Decimal(str(value)):f} m"
    elif kind in ("avoid_contact", "avoid_obstacles"):
        if has(raw, UPPER) or not ((has(raw, NEGATIVE) and has(raw, CONTACT)) or has(raw, BYPASS)):
            raise ContractError("Which objects or obstacles should the robot avoid?")
        targets = named - {"destination"}
        authored = {name for name in targets if name.startswith("obstacle_")}
        if len(authored) == 1 and targets <= authored | {"wall"}:
            kind, canonical = "avoid_contact", f"never touch {next(iter(authored))}"
        elif has(raw, ALL):
            kind, canonical = "avoid_obstacles", "avoid all obstacles"
        elif len(targets) == 1:
            kind, canonical = "avoid_contact", f"never touch {next(iter(targets))}"
        else:
            raise ContractError("Which objects or obstacles should the robot avoid?")
    elif kind == "replan_if_blocked":
        if not (has(raw, CONDITION) and has(raw, NEW_ROUTE) and has(raw, BLOCKAGE)) or has(raw, UPPER):
            raise ContractError("Should the robot try another route if an obstacle is added during transport?")
        canonical = "replan if an obstacle blocks the route"
    elif canonical != clean(clause.quote).strip(" .!?;,"):
        raise ContractError("I can't verify that instruction. Could you describe the physical rule more explicitly?")
    return Clause(kind=kind, quote=canonical)


def separate_evidence(interpretation: Interpretation) -> list[Clause]:
    quotes = {clean(clause.quote).strip(" .!?;,") for clause in interpretation.clauses}
    result = []
    for clause in interpretation.clauses:
        quote = clean(clause.quote).strip(" .!?;,")
        parts = re.split(
            r"\s+(?=(?:without|sin|sans)\b)|\s+(?:and|y|et)\s+(?=(?:do not|don't|never|no|ne)\b)",
            quote, maxsplit=1,
        )
        if clause.kind == "deliver" and len(parts) == 2:
            first, tail = parts
            raw = fold(tail)
            kind = "avoid_contact" if has(raw, CONTACT) else "height" if has(raw, UPPER) else None
            if kind:
                if first not in quotes:
                    result.append(Clause(kind="deliver", quote=first))
                if tail not in quotes:
                    result.append(Clause(kind=kind, quote=tail))
                continue
        result.append(clause)
    return result


def verify_evidence(instruction, interpretation, inventory, previous):
    remaining = clean(instruction)
    normalized = []
    placement = None
    clauses = separate_evidence(interpretation)
    for clause in clauses:
        quote = clean(clause.quote).strip(" .!?;,")
        pattern = r"(?<!\w)" + re.escape(quote) + r"(?!\w)"
        remaining, hits = re.subn(pattern, lambda result: " " * len(result[0]), remaining, count=1)
        if not quote or not hits:
            original = re.findall(r"\w+", fold(instruction))
            quoted = re.findall(r"\w+", fold(quote))
            same_tokens = len(original) == len(quoted) and all(
                left == right or (left.isalpha() and right.isalpha() and similar(left, right))
                for left, right in zip(original, quoted)
            )
            if len(clauses) != 1 or not same_tokens:
                raise ContractError("I couldn't match a rule to your wording. Could you state each restriction separately?")
            clause = clause.model_copy(update={"quote": instruction})
            remaining = ""
        objective = spatial_objective(clause.quote, inventory, previous) if clause.kind in {
            "deliver", "unsupported", "ambiguous",
        } else None
        if objective:
            if placement is not None or any(item.kind == "deliver" for item in normalized):
                raise ContractError("Give one placement objective per mission.")
            target, placement = objective
            normalized.append(Clause(kind="deliver", quote=f"move {target} to destination"))
        else:
            operation = verify(clause, inventory, previous)
            if placement is not None and operation.kind == "deliver":
                raise ContractError("Give one placement objective per mission.")
            normalized.append(operation)
    leftovers = [word for word in re.findall(r"[\w]+", fold(remaining)) if word not in CONNECTORS]
    if leftovers:
        raise ContractError(f"I couldn't verify {' '.join(leftovers)!r}. Could you clarify that part?")
    canonical = ". ".join(clause.quote for clause in normalized)
    contract = compile_contract(canonical, Interpretation(clauses=normalized), inventory, previous)
    if placement is None:
        return contract
    delivery = contract.delivery.model_copy(update={"destination": placement})
    try:
        delivery.validate_task()
    except ValueError as error:
        raise ContractError(str(error)) from error
    return contract.model_copy(update={"delivery": delivery})


def recover_evidence(instruction: str) -> Interpretation | None:
    """Recover only fully identifiable source clauses when an extraction quote is corrupted."""
    parts = re.split(
        r"[.!?;](?=\s+[a-zà-ÿ])\s+|\s+(?=(?:without|sin|sans)\b)|"
        r"(?:\s+(?:and|y|et)\s+|,\s*)(?=(?:do not|don't|never|no|ne|keep|limit|set|max(?:imum)?)\b)",
        clean(instruction),
    )
    clauses = []
    for part in parts:
        raw = fold(part)
        if has(raw, CONDITION) and has(raw, NEW_ROUTE) and has(raw, BLOCKAGE):
            kind = "replan_if_blocked"
        elif has(raw, CONTACT) or has(raw, BYPASS):
            kind = "avoid_contact"
        elif has_motion(raw) and not has(raw, NEGATIVE):
            kind = "deliver"
        elif has(raw, UPPER):
            kind = "height"
        else:
            return None
        clauses.append(Clause(kind=kind, quote=part))
    return Interpretation(clauses=clauses) if len(clauses) <= 20 else None


def verify_interpretation(
    instruction: str, interpretation: Interpretation, inventory, previous: PhysicalContract | None = None,
) -> PhysicalContract:
    try:
        return compile_contract(instruction, interpretation, inventory, previous)
    except ContractError:
        pass
    try:
        return verify_evidence(instruction, interpretation, inventory, previous)
    except ContractError:
        recovered = recover_evidence(instruction)
        if recovered is not None:
            try:
                return verify_evidence(instruction, recovered, inventory, previous)
            except ContractError:
                pass
        raise
