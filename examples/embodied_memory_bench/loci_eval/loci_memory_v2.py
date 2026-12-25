"""LOCI v2 structured spatiotemporal object-state, owner-habit, and anti-loop memory.

Strictly runtime-clean: consumes only observation-time fields listed in ALLOWED_STEP_KEYS
(and observable probe step feedback for ProbeGuard). No GPU, torch, transformers, or
network imports. Compatible with numpy 1.24+ and 2.x, and loci-stdb==0.6.0.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

from loci import LocalLociClient, WorldState

K_FULL = 6
K_COMPACT = 4
DEFAULT_MAX_COMPACT_MEMORY_TOKENS = 2000
MAX_HISTORICAL_IMAGES = 11
RETRIEVED_HEADER = "## embodied_memorizer Retrieved"
COLLECTION_NAME = "loci_data"
DEFAULT_TEXT_VEC_DIM = 16

ALLOWED_STEP_KEYS = frozenset(
    {
        "t",
        "session",
        "step",
        "room",
        "scene",
        "image",
        "pos",
        "rot",
        "action_type",
        "target",
        "nl",
        "success",
        "message",
        "note",
        "note_facts",
    }
)

FORBIDDEN_RUNTIME_KEYS = frozenset(
    {
        "visible_objects",
        "expected_actions",
        "hidden_rules",
        "memory_cues",
        "memory_cue_exposed",
        "evaluation_hooks",
        "state_changes",
        "sub_tasks",
        "required_memory_integration",
        "event_memory_tag",
        "hard_context",
        "memory_namespace",
        "source_episode_id",
        "task_success",
        "task_progress",
        "subgoal_reward",
        "observation_note",
        "rule_id",
        "scene_metadata",
        "abstention_contract",
        "answerability",
        "allow_memory_insufficient",
        "optimal_steps",
        "task_object_label",
    }
)

_ROOMS = ("LivingRoom", "Bathroom", "Kitchen", "Bedroom")
_ROOM_NORM = {r.lower(): r for r in _ROOMS}

_PREFIX_ADJECTIVES = (
    "blue",
    "red",
    "green",
    "white",
    "black",
    "brown",
    "yellow",
    "pink",
    "purple",
    "orange",
    "gray",
    "grey",
    "silver",
    "gold",
    "golden",
    "bronze",
    "dark",
    "light",
    "wooden",
    "wood",
    "metal",
    "metallic",
    "plastic",
    "glass",
    "ceramic",
    "clear",
    "small",
    "tiny",
    "large",
    "big",
    "tall",
    "short",
    "wide",
    "round",
    "square",
    "open",
    "closed",
    "cleaned",
    "clean",
    "dirty",
    "sliced",
    "cooked",
    "heated",
    "cooled",
    "filled",
    "empty",
    "broken",
    "lit",
    "unlit",
    "wet",
    "dry",
    "hot",
    "cold",
    "old",
    "new",
    "unused",
    "used",
    "other",
    "beige",
    "tan",
    "navy",
)

_CANONICAL_SYNONYMS = {
    "alarmclock": "AlarmClock",
    "apple": "Apple",
    "armchair": "ArmChair",
    "baseballbat": "BaseballBat",
    "basketball": "Basketball",
    "bed": "Bed",
    "book": "Book",
    "books": "Book",
    "bookshelf": "Shelf",
    "bottle": "Bottle",
    "bowl": "Bowl",
    "bowls": "Bowl",
    "box": "Box",
    "bread": "Bread",
    "breadloaf": "Bread",
    "butterknife": "ButterKnife",
    "cabinet": "Cabinet",
    "candle": "Candle",
    "cart": "Cart",
    "cd": "CD",
    "cellphone": "CellPhone",
    "chair": "Chair",
    "chairs": "Chair",
    "cloth": "Cloth",
    "coffeemachine": "CoffeeMachine",
    "coffeetable": "CoffeeTable",
    "couch": "Sofa",
    "counter": "CounterTop",
    "countertop": "CounterTop",
    "creditcard": "CreditCard",
    "cup": "Cup",
    "cups": "Cup",
    "desk": "Desk",
    "diningtable": "DiningTable",
    "dishsponge": "DishSponge",
    "draw": "Drawer",
    "drawer": "Drawer",
    "drawers": "Drawer",
    "dresser": "Dresser",
    "egg": "Egg",
    "fork": "Fork",
    "fridge": "Fridge",
    "garbagecan": "GarbageCan",
    "glassbottle": "Bottle",
    "keychain": "KeyChain",
    "knife": "Knife",
    "ladle": "Ladle",
    "lamp": "Lamp",
    "laptop": "Laptop",
    "lettuce": "Lettuce",
    "lightswitch": "LightSwitch",
    "magazine": "Magazine",
    "microwave": "Microwave",
    "mug": "Mug",
    "mugs": "Mug",
    "newspaper": "Newspaper",
    "nightstand": "SideTable",
    "ottoman": "Ottoman",
    "oven": "Oven",
    "pan": "Pan",
    "papertowel": "PaperTowelRoll",
    "papertowelroll": "PaperTowelRoll",
    "pen": "Pen",
    "pencil": "Pencil",
    "peppershaker": "PepperShaker",
    "phone": "CellPhone",
    "pillow": "Pillow",
    "plant": "HousePlant",
    "plate": "Plate",
    "plates": "Plate",
    "plunger": "Plunger",
    "pot": "Pot",
    "potato": "Potato",
    "pottedplant": "HousePlant",
    "refrigerator": "Fridge",
    "remote": "RemoteControl",
    "remotecontrol": "RemoteControl",
    "safe": "Safe",
    "saltshaker": "SaltShaker",
    "sculpture": "Statue",
    "shelf": "Shelf",
    "shelvingunit": "ShelvingUnit",
    "sidetable": "SideTable",
    "sink": "Sink",
    "sinkbasin": "SinkBasin",
    "soapbar": "SoapBar",
    "soapbottle": "SoapBottle",
    "sofa": "Sofa",
    "spatula": "Spatula",
    "sponge": "DishSponge",
    "spoon": "Spoon",
    "spraybottle": "SprayBottle",
    "statue": "Statue",
    "stool": "Stool",
    "stove": "StoveBurner",
    "stoveburner": "StoveBurner",
    "table": "Table",
    "teapot": "Kettle",
    "television": "Television",
    "tissuebox": "TissueBox",
    "toaster": "Toaster",
    "toilet": "Toilet",
    "toiletpaper": "ToiletPaper",
    "toilettank": "Toilet",
    "tomato": "Tomato",
    "towel": "Towel",
    "trash": "GarbageCan",
    "trashcan": "GarbageCan",
    "tray": "Tray",
    "tv": "Television",
    "tvstand": "TVStand",
    "vanity": "CounterTop",
    "vase": "Vase",
    "watch": "Watch",
    "wateringcan": "WateringCan",
    "winebottle": "WineBottle",
    "woodenstool": "Stool",
}

_FILLER_TOKENS = frozenset(
    {
        "wall",
        "walls",
        "ceiling",
        "door",
        "doorframe",
        "doorway",
        "window",
        "windowframe",
        "shadow",
        "shadows",
        "background",
        "foreground",
        "corner",
        "left",
        "right",
        "top",
        "bottom",
        "center",
        "middle",
        "room",
        "area",
        "handle",
        "handles",
        "knob",
        "knobs",
        "drawerfront",
        "drawerhandle",
        "faucet",
        "drain",
        "tile",
        "tiles",
        "gradient",
        "textprompt",
        "object",
        "objects",
        "item",
        "items",
        "furniture",
        "surface",
        "surfaces",
        "nothing",
        "none",
        "no",
        "other",
        "below",
        "above",
        "under",
        "beside",
        "near",
        "next",
        "frame",
        "image",
        "view",
        "side",
        "back",
        "front",
        "edge",
        "panel",
        "panels",
        "textured",
        "plain",
        "visible",
        "movable",
        "small",
        "floor",
        "rug",
        "carpet",
        "picture",
        "pictureframe",
        "curtain",
        "curtains",
        "blinds",
        "mirror",
        "opendrawer",
        "closeddrawer",
    }
)

_FURNITURE_TYPES = frozenset(
    {
        "ArmChair",
        "Bed",
        "Cabinet",
        "Cart",
        "Chair",
        "CoffeeMachine",
        "CoffeeTable",
        "CounterTop",
        "Desk",
        "DiningTable",
        "Dresser",
        "Fridge",
        "GarbageCan",
        "Microwave",
        "Ottoman",
        "Oven",
        "Safe",
        "Shelf",
        "ShelvingUnit",
        "SideTable",
        "Sink",
        "SinkBasin",
        "Sofa",
        "Stool",
        "StoveBurner",
        "Table",
        "Television",
        "Toaster",
        "Toilet",
        "TVStand",
    }
)

_STATE_PREFIX_MAP = {
    "open": "open",
    "opened": "open",
    "closed": "closed",
    "locked": "locked",
    "cleaned": "clean",
    "clean": "clean",
    "dirty": "dirty",
    "lit": "on",
    "unlit": "off",
}

_TRIVIAL_ACTIONS = frozenset(
    {"Done", "MemoryInsufficient", "RotateLeft", "RotateRight", "MoveForward"}
)

_DURABLE_FAIL_KINDS = frozenset({"locked", "preference_violation", "invalid_placement"})
_STOP_QUERY_WORDS = frozenset(
    {
        "Location",
        "Container",
        "Place",
        "Room",
        "Area",
        "Spot",
        "Object",
        "Item",
        "Habit",
        "Household",
        "Preference",
        "Home",
        "House",
        "Concealed",
        "Openable",
        "Storage",
        "Surface",
        "Furniture",
        "Something",
        "Task",
        "Action",
    }
)

_NOTE_FACT_RE = re.compile(
    r"^\s*(?:(?:an?|the)\s+)?([A-Za-z][A-Za-z0-9_ ]{1,36}?)\s+"
    r"(on\s+top\s+of|inside\s+of|next\s+to|inside|into|onto|on|in|under|beside|near|at)\s+"
    r"(?:(?:an?|the)\s+)?([A-Za-z][A-Za-z0-9_ ]{1,32}?)\s*$",
    re.IGNORECASE,
)

_PUT_NL_RE = re.compile(
    r"^(?:Try\s+placing|Place|Put|Move)\s+"
    r"(?:(?:cleaned|clean|dirty|sliced|cooked|heated|cooled|filled|empty)\s+)?"
    r"([A-Za-z][A-Za-z0-9_]*)\s+"
    r"(?:casually\s+)?"
    r"(on|into|in|inside|to)\s+"
    r"([A-Za-z][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

_VERB_TARGET_NL_RE = re.compile(
    r"^(?:Pick\s+up|Navigate\s+to|Open|Close|Toggle\s+on|Toggle\s+off|Leave|Arrive\s+in)\s+"
    r"(?:(?:cleaned|clean|dirty|sliced|cooked|heated|cooled)\s+)?"
    r"([A-Za-z][A-Za-z0-9_]*)",
    re.IGNORECASE,
)

_OBJ_TERM_RE = re.compile(
    r"\b(?:the|this|that|a|an|my|bring(?:\s+back)?|hide|store|find|get|fetch|put|place|take)\s+"
    r"([A-Z][A-Za-z0-9]+)"
)


def estimate_tokens(text: str) -> int:
    """Conservative pure-Python token estimate (~3.5 chars/token for pipe/JSON text)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.5))


def _alpha_lower(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def _is_generic_filler(raw: str) -> bool:
    al = _alpha_lower(raw)
    if not al or al in _FILLER_TOKENS:
        return True
    return bool(al.endswith(("object", "objects", "frame", "handle", "knob", "texture")))


def normalize_type(name: str | None) -> str:
    """Normalize an object/receptacle type or simulator ID to canonical CamelCase."""
    if not name:
        return ""
    text = str(name).strip()
    if not text:
        return ""
    if "|" in text:
        text = text.split("|", 1)[0].strip()
    text = re.sub(r"_\d+$", "", text)
    text = re.sub(r"\s+", "", text)
    al = _alpha_lower(text)
    if not al:
        return ""
    if al in _ROOM_NORM:
        return _ROOM_NORM[al]
    if al in _CANONICAL_SYNONYMS:
        return _CANONICAL_SYNONYMS[al]
    # Strip known leading color/state/material adjectives only when exact lookup misses.
    for pref in sorted(_PREFIX_ADJECTIVES, key=len, reverse=True):
        if al.startswith(pref) and len(al) > len(pref) + 1:
            rest = al[len(pref) :]
            if rest in _CANONICAL_SYNONYMS:
                return _CANONICAL_SYNONYMS[rest]
            if rest in _FILLER_TOKENS:
                return ""
    # Preserve CamelCase token if alphanumeric.
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text)
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def canonical_object_id(target: str | None) -> str:
    """Preserve simulator pipe IDs verbatim; otherwise return normalized type."""
    if not target:
        return ""
    text = str(target).strip()
    if not text:
        return ""
    if "|" in text:
        return text
    return normalize_type(text)


def _short_id(obj_id: str) -> str:
    if not obj_id:
        return ""
    if "|" not in obj_id:
        return obj_id
    parts = obj_id.split("|")
    base = parts[0]
    if len(parts) >= 4 and parts[1].startswith(("+", "-")):
        tail = f"/{parts[4]}" if len(parts) >= 5 and re.fullmatch(r"[A-Za-z]+", parts[4]) else ""
        return f"{base}({parts[1][:5]},{parts[3][:5]}){tail}"
    if len(parts) >= 2 and parts[1] == "surface":
        return f"{base}#{'/'.join(parts[2:])}"
    if len(parts) >= 2:
        rest = "-".join(p.replace("___", ".") for p in parts[1:] if p)
        return f"{base}#{rest}"
    return obj_id


def _normalize_relation(rel: str | None) -> str:
    r = (rel or "").strip().lower()
    if r in ("in", "into", "inside", "inside of"):
        return "in"
    return "on"


def _extract_subpart_from_target(target: str | None) -> str:
    """Extract trailing semantic subpart like SinkBasin from a pipe-delimited ID."""
    if not target or "|" not in target:
        return ""
    tail = target.rsplit("|", 1)[-1].strip()
    if tail and re.fullmatch(r"[A-Z][A-Za-z]+", tail) and tail.lower() != "surface":
        return normalize_type(tail)
    return ""


def parse_action_target(
    action_type: str | None,
    target: str | None,
    nl: str | None,
) -> dict[str, str]:
    """Parse action target ID and semantic object/receptacle names (resolving nl mismatch)."""
    act = (action_type or "").strip()
    tgt_id = canonical_object_id(target)
    nl_text = (nl or "").strip()
    id_type = normalize_type(tgt_id)
    subpart = _extract_subpart_from_target(tgt_id)

    res = {
        "action_type": act,
        "object_id": "",
        "object_type": "",
        "receptacle_id": "",
        "receptacle_type": "",
        "receptacle_parent_type": "",
        "nl_object_type": "",
        "nl_receptacle_type": "",
        "relation": "on",
    }

    if act == "PutObject":
        res["receptacle_id"] = tgt_id
        res["receptacle_parent_type"] = id_type
        m = _PUT_NL_RE.match(nl_text)
        if m:
            res["nl_object_type"] = normalize_type(m.group(1))
            res["relation"] = _normalize_relation(m.group(2))
            res["nl_receptacle_type"] = normalize_type(m.group(3))
        res["object_type"] = res["nl_object_type"]
        res["receptacle_type"] = res["nl_receptacle_type"] or subpart or id_type
        return res

    if act == "PickUp":
        res["object_id"] = tgt_id
        m = _VERB_TARGET_NL_RE.match(nl_text)
        if m:
            res["nl_object_type"] = normalize_type(m.group(1))
        res["object_type"] = id_type or res["nl_object_type"]
        return res

    if act in ("LeaveRoom", "EnterRoom"):
        room = normalize_type(target) or normalize_type(nl_text)
        res["receptacle_id"] = room
        res["receptacle_type"] = room
        res["receptacle_parent_type"] = room
        return res

    m = _VERB_TARGET_NL_RE.match(nl_text)
    if m:
        res["nl_receptacle_type"] = normalize_type(m.group(1))
    res["object_id"] = tgt_id
    res["object_type"] = id_type or res["nl_receptacle_type"]
    res["receptacle_id"] = tgt_id
    res["receptacle_parent_type"] = id_type
    res["receptacle_type"] = res["nl_receptacle_type"] or subpart or id_type
    return res


def sanitize_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a clean allowlist copy of observation steps (drops all non-allowed keys)."""
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(steps or []):
        if not isinstance(raw, dict):
            continue
        clean: dict[str, Any] = {}
        for k in ALLOWED_STEP_KEYS:
            if k not in raw:
                continue
            v = raw[k]
            if k == "pos" and isinstance(v, dict):
                clean[k] = {
                    ax: float(v.get(ax, 0.0) or 0.0)
                    for ax in ("x", "y", "z")
                    if isinstance(v.get(ax, 0.0), (int, float))
                }
            elif k == "note_facts" and isinstance(v, list):
                facts = []
                for f in v:
                    if not isinstance(f, dict):
                        continue
                    facts.append(
                        {
                            fk: f[fk]
                            for fk in ("object", "rel", "receptacle", "state")
                            if fk in f and f[fk] is not None
                        }
                    )
                clean[k] = facts
            else:
                clean[k] = v
        if "t" not in clean or clean["t"] is None:
            clean["t"] = idx
        out.append(clean)
    return out


def query_terms_from_instruction(instruction: str) -> tuple[list[str], list[str]]:
    """Extract canonical target object types and room names from instruction text."""
    text = instruction or ""
    objs: list[str] = []
    seen: set[str] = set()
    for m in _OBJ_TERM_RE.finditer(text):
        raw = m.group(1)
        if raw in _ROOMS or raw in _STOP_QUERY_WORDS:
            continue
        nt = normalize_type(raw)
        if nt and nt not in _ROOMS and nt not in _STOP_QUERY_WORDS and nt not in seen:
            seen.add(nt)
            objs.append(nt)
    rooms = [r for r in _ROOMS if r in text]
    return objs, rooms


def _extract_leading_state(raw_name: str) -> str:
    low = (raw_name or "").strip().lower()
    for tok in re.split(r"[\s_]+", low):
        if tok in _STATE_PREFIX_MAP:
            return _STATE_PREFIX_MAP[tok]
    for pref, st in _STATE_PREFIX_MAP.items():
        if (
            low.startswith(pref)
            and len(low) > len(pref) + 2
            and _alpha_lower(low[len(pref) :]) in _CANONICAL_SYNONYMS
        ):
            return st
    return ""


def _clean_note_entity(raw: str) -> tuple[str, str]:
    """Return (canonical_type, extracted_state) or ('', '') if filler."""
    text = (raw or "").strip()
    if not text or _is_generic_filler(text):
        return "", ""
    # Strip leading qualifiers like "Plant in Pot" -> "HousePlant" or "Small Blue Cup" -> "Cup".
    if re.search(r"\bin\s+(?:a\s+)?pot\b", text, re.IGNORECASE):
        text = re.sub(r"\bin\s+(?:a\s+)?pot\b", "", text, flags=re.IGNORECASE).strip()
    if re.search(r"\bwith\b", text, re.IGNORECASE):
        text = re.split(r"\bwith\b", text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    state = _extract_leading_state(text)
    toks = [t for t in re.split(r"[\s_]+", text) if t]
    # Try full joined string first (handles "Side Table", "Coffee Table", "Cell Phone").
    joined = normalize_type("".join(toks))
    if joined and _alpha_lower(joined) in _CANONICAL_SYNONYMS:
        return joined, state
    # Drop leading adjectives/states and try remaining suffix.
    idx = 0
    while idx < len(toks) - 1 and _alpha_lower(toks[idx]) in _PREFIX_ADJECTIVES:
        idx += 1
    tail = "".join(toks[idx:])
    if _is_generic_filler(tail):
        return "", ""
    norm = normalize_type(tail)
    if not norm or _is_generic_filler(norm):
        return "", ""
    return norm, state


def extract_note_sightings(note: str | None, step: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract deduplicated passive object sightings from structured note_facts and/or note."""
    t = int(step.get("t", 0))
    session = int(step.get("session", 0) or 0)
    room = str(step.get("room") or "room")
    scene = str(step.get("scene") or room)

    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _push(raw_obj: str, rel: str, raw_rec: str, state: str, source: str) -> None:
        obj, obj_state = _clean_note_entity(raw_obj)
        rec_clean = (raw_rec or "").strip()
        rec_low = _alpha_lower(rec_clean)
        if not obj or not rec_clean:
            return
        if obj == "Floor" or obj in _ROOMS:
            return
        if rec_low in ("wall", "walls", "ceiling", "shadow", "shadows", "background", "frame"):
            return
        is_floor = rec_low == "floor"
        if is_floor and obj in _FURNITURE_TYPES:
            return
        rec, _ = _clean_note_entity(rec_clean) if not is_floor else ("Floor", "")
        if not rec or rec == obj:
            return
        # Drop pure room-fixture clutter like "Faucet on Sink", "TV on TVStand" if filler passed.
        if obj in _FURNITURE_TYPES and rec in _FURNITURE_TYPES and obj != "Box":
            return
        key = (obj, rec)
        if key in seen:
            return
        seen.add(key)
        conf = 0.25 if is_floor else (0.65 if source == "note_fact" else 0.5)
        out.append(
            {
                "object_type": obj,
                "rel": _normalize_relation(rel),
                "receptacle_type": rec,
                "state": state or obj_state or "observed",
                "t": t,
                "session": session,
                "room": room,
                "scene": scene,
                "confidence": conf,
                "source": source,
            }
        )

    facts = step.get("note_facts")
    if isinstance(facts, list):
        for f in facts:
            if not isinstance(f, dict):
                continue
            _push(
                str(f.get("object") or ""),
                str(f.get("rel") or "on"),
                str(f.get("receptacle") or ""),
                str(f.get("state") or ""),
                "note_fact",
            )

    text = str(note if note is not None else (step.get("note") or "")).strip()
    if text:
        for chunk in re.split(r"[;.\n]+", text):
            c = chunk.strip()
            if not c or re.match(r"^(?:no|none|only|there|nothing)\b", c, re.IGNORECASE):
                continue
            m = _NOTE_FACT_RE.match(c)
            if not m:
                continue
            rel_word = m.group(2).lower()
            if any(w in rel_word for w in ("under", "beside", "near", "next")):
                continue
            _push(m.group(1), rel_word, m.group(3), "", "note")
    return out


def format_step_feedback(message: str | None, success: Any) -> str:
    """Format env feedback while preserving durable failure terms (locked, violation, etc.)."""
    msg = re.sub(r"\s+", " ", str(message or "")).strip()
    if msg:
        return msg[:220]
    if success is False:
        return "Action failed"
    if success is True:
        return "Succeeded"
    return ""


_LOCKED_RE = re.compile(r"\blocked\b", re.IGNORECASE)


def _classify_failure(action_type: str, message: str, nl: str, success: Any) -> str:
    ml = (message or "").lower()
    nl_l = (nl or "").lower()
    if _LOCKED_RE.search(ml):
        return "locked"
    if "preference violation" in ml or "household habit" in ml or "try placing" in nl_l:
        return "preference_violation"
    if "not a valid object type" in ml:
        return "invalid_placement"
    if "no valid positions" in ml:
        return "no_valid_position"
    if "navigate to it first" in ml:
        return "needs_navigate"
    if "blocked" in ml:
        return "blocked_navigation"
    if "critical memory-dependent error" in ml:
        return "critical_memory_error"
    if success is False or ml.startswith(("action failed", "failed to")):
        return "action_failed"
    return ""


def _is_human_intervention(step: dict[str, Any]) -> bool:
    act = str(step.get("action_type") or "")
    msg = str(step.get("message") or "").lower()
    nl = str(step.get("nl") or "").lower()
    return act == "HumanIntervention" or "human intervention" in msg or "human intervention" in nl


def extract_correction_chains(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract Preference Violation -> HumanIntervention -> corrected PutObject chains."""
    clean = sorted(sanitize_steps(steps), key=lambda s: int(s.get("t", 0)))
    chains: list[dict[str, Any]] = []
    n = len(clean)
    for idx, s in enumerate(clean):
        if not _is_human_intervention(s):
            continue
        session = s.get("session")
        room = str(s.get("room") or "room")
        scene = str(s.get("scene") or room)
        t_int = int(s.get("t", idx))

        rejected = None
        for back in range(idx - 1, max(-1, idx - 4), -1):
            ps = clean[back]
            if ps.get("session") != session:
                break
            if ps.get("action_type") == "PutObject":
                msg_l = str(ps.get("message") or "").lower()
                nl_l = str(ps.get("nl") or "").lower()
                if ps.get("success") is False or "preference" in msg_l or "try placing" in nl_l:
                    rejected = ps
                    break
                if rejected is None:
                    rejected = ps

        corrected_put = None
        corrected_nav = None
        for fwd in range(idx + 1, min(n, idx + 5)):
            ns = clean[fwd]
            if ns.get("session") != session or _is_human_intervention(ns):
                break
            nact = ns.get("action_type")
            if nact == "PickUp":
                break
            if nact == "Navigate" and corrected_nav is None:
                corrected_nav = ns
            if nact == "PutObject":
                corrected_put = ns
                break

        rej_parsed = (
            parse_action_target(
                rejected.get("action_type"), rejected.get("target"), rejected.get("nl")
            )
            if rejected
            else {}
        )
        corr_step = corrected_put or corrected_nav
        corr_parsed = (
            parse_action_target(
                corr_step.get("action_type"), corr_step.get("target"), corr_step.get("nl")
            )
            if corr_step
            else {}
        )

        # Look slightly further back for PickUp ID if available.
        obj_id = ""
        obj_type = corr_parsed.get("object_type") or rej_parsed.get("object_type") or ""
        for back in range(idx - 1, max(-1, idx - 8), -1):
            ps = clean[back]
            if ps.get("session") != session:
                break
            if ps.get("action_type") == "PickUp" and ps.get("success") is True:
                pk = parse_action_target("PickUp", ps.get("target"), ps.get("nl"))
                obj_id = pk["object_id"]
                obj_type = obj_type or pk["object_type"]
                break

        corr_ok = bool(corrected_put and corrected_put.get("success") is True)
        physics_failed = bool(
            corrected_put
            and corrected_put.get("success") is False
            and _classify_failure(
                "PutObject",
                str(corrected_put.get("message") or ""),
                str(corrected_put.get("nl") or ""),
                corrected_put.get("success"),
            )
            in ("no_valid_position", "action_failed")
        )
        chains.append(
            {
                "object_id": obj_id,
                "object_type": obj_type,
                "rejected_receptacle_id": rej_parsed.get("receptacle_id", ""),
                "rejected_receptacle_type": rej_parsed.get("receptacle_type", ""),
                "rejected_parent_type": rej_parsed.get("receptacle_parent_type", ""),
                "corrected_receptacle_id": corr_parsed.get("receptacle_id", ""),
                "corrected_receptacle_type": corr_parsed.get("receptacle_type", ""),
                "corrected_parent_type": corr_parsed.get("receptacle_parent_type", ""),
                "relation": corr_parsed.get("relation", "on"),
                "t_rejected": int(rejected["t"]) if rejected else None,
                "t_intervention": t_int,
                "t_corrected": int(corr_step["t"]) if corr_step else None,
                "corrected_put_success": corr_ok,
                "physics_failed": physics_failed,
                "session": session,
                "room": room,
                "scene": scene,
                "evidence_rank": 4 if corr_ok else 3,
                "message": format_step_feedback(s.get("message"), s.get("success")),
            }
        )
    return chains


def _record_prior(
    state: dict[str, Any], loc: str, loc_id: str, t: int, session: Any, room: str, reason: str
) -> None:
    if not loc:
        return
    priors = state.setdefault("prior_locations", [])
    if priors and priors[-1].get("receptacle") == loc and priors[-1].get("receptacle_id") == loc_id:
        return
    priors.append(
        {
            "receptacle": loc,
            "receptacle_id": loc_id,
            "t": t,
            "session": session,
            "room": room,
            "reason": reason,
        }
    )


def extract_object_states(
    steps: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    """Extract dual instance+type object states, receptacle states, and move history.

    Priority: own successful action+feedback (4) > failed action/constraint (3)
              >= human-intervention correction (3-4) > VLM note sighting (1).
    """
    clean = sorted(sanitize_steps(steps), key=lambda s: int(s.get("t", 0)))
    chains = extract_correction_chains(clean)
    corr_by_t = {c["t_corrected"]: c for c in chains if c.get("t_corrected") is not None}

    states: dict[str, dict[str, Any]] = {}
    move_events: list[dict[str, Any]] = []
    holding: dict[str, Any] | None = None
    last_session: Any = None

    def _upsert_state(
        key: str,
        *,
        object_type: str,
        kind: str,
        location: str,
        receptacle_id: str,
        parent_type: str,
        relation: str,
        status: str,
        t: int,
        session: Any,
        room: str,
        scene: str,
        action_type: str,
        evidence_rank: int,
        confidence: float,
        source: str,
        pos: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prev = states.get(key)
        if prev is not None:
            prev_rank = int(prev.get("evidence_rank", 0))
            if evidence_rank < prev_rank:
                return prev
            prev_loc = str(prev.get("current_location") or "")
            prev_id = str(prev.get("receptacle_id") or "")
            if (
                evidence_rank >= 3
                and prev_loc
                and prev_loc not in ("held_by_agent", "")
                and (
                    prev_loc != location or (receptacle_id and prev_id and prev_id != receptacle_id)
                )
            ):
                _record_prior(
                    prev,
                    prev_loc,
                    prev_id,
                    int(prev.get("last_t", 0)),
                    prev.get("session"),
                    str(prev.get("room") or ""),
                    "moved" if kind == "object" else "state_changed",
                )
            prev.update(
                {
                    "object_type": object_type or prev.get("object_type", ""),
                    "kind": kind,
                    "current_location": location,
                    "receptacle_id": receptacle_id,
                    "receptacle_parent_type": parent_type,
                    "relation": relation,
                    "state": status,
                    "last_t": t,
                    "session": session,
                    "room": room,
                    "scene": scene,
                    "last_action": action_type,
                    "evidence_rank": max(prev_rank, evidence_rank),
                    "confidence": confidence,
                    "source": source,
                    "pos": pos or prev.get("pos", {}),
                }
            )
            return prev

        rec = {
            "object_key": key,
            "object_type": object_type,
            "kind": kind,
            "current_location": location,
            "receptacle_id": receptacle_id,
            "receptacle_parent_type": parent_type,
            "relation": relation,
            "state": status,
            "last_t": t,
            "first_t": t,
            "session": session,
            "room": room,
            "scene": scene,
            "last_action": action_type,
            "evidence_rank": evidence_rank,
            "confidence": confidence,
            "source": source,
            "prior_locations": [],
            "alt_locations": {},
            "seen_count": 1,
            "pos": pos or {},
        }
        states[key] = rec
        return rec

    for s in clean:
        t = int(s.get("t", 0))
        session = s.get("session")
        if last_session is not None and session != last_session:
            holding = None
        last_session = session

        room = str(s.get("room") or "room")
        scene = str(s.get("scene") or room)
        act = str(s.get("action_type") or "")
        tgt = s.get("target")
        nl = str(s.get("nl") or "")
        ok = s.get("success")
        msg = str(s.get("message") or "")
        pos = s.get("pos") if isinstance(s.get("pos"), dict) else {}
        parsed = parse_action_target(act, tgt, nl)
        fail_kind = _classify_failure(act, msg, nl, ok)

        if act == "PickUp" and ok is True:
            obj_id = parsed["object_id"] or parsed["object_type"]
            obj_type = parsed["object_type"]
            if obj_id:
                prev_st = states.get(obj_id)
                holding = {
                    "object_id": obj_id,
                    "object_type": obj_type,
                    "t_pickup": t,
                    "room": room,
                    "scene": scene,
                    "from_receptacle": prev_st["current_location"]
                    if prev_st and prev_st["current_location"] != "held_by_agent"
                    else "",
                    "from_receptacle_id": prev_st["receptacle_id"] if prev_st else "",
                }
                _upsert_state(
                    obj_id,
                    object_type=obj_type,
                    kind="object",
                    location="held_by_agent",
                    receptacle_id="",
                    parent_type="",
                    relation="held",
                    status="held",
                    t=t,
                    session=session,
                    room=room,
                    scene=scene,
                    action_type="PickUp",
                    evidence_rank=4,
                    confidence=1.0,
                    source="action",
                    pos=pos,
                )

        elif act == "PutObject":
            is_corr = t in corr_by_t
            corr = corr_by_t.get(t)
            obj_id = (holding["object_id"] if holding else "") or (
                corr["object_id"] if corr else ""
            )
            obj_type = (
                parsed["object_type"]
                or (holding["object_type"] if holding else "")
                or (corr["object_type"] if corr else "")
            )
            obj_key = obj_id or obj_type
            rec_type = parsed["receptacle_type"]
            rec_id = parsed["receptacle_id"]
            rec_parent = parsed["receptacle_parent_type"]
            rel = parsed["relation"]

            if ok is True and obj_key and rec_type:
                from_rec = holding["from_receptacle"] if holding else ""
                from_id = holding["from_receptacle_id"] if holding else ""
                t_pk = holding["t_pickup"] if holding else t
                _upsert_state(
                    obj_key,
                    object_type=obj_type,
                    kind="object",
                    location=rec_type,
                    receptacle_id=rec_id,
                    parent_type=rec_parent,
                    relation=rel,
                    status="placed",
                    t=t,
                    session=session,
                    room=room,
                    scene=scene,
                    action_type="PutObject",
                    evidence_rank=4,
                    confidence=1.0,
                    source="correction" if is_corr else "action",
                    pos=pos,
                )
                move_events.append(
                    {
                        "object_key": obj_key,
                        "object_type": obj_type,
                        "from_receptacle": from_rec,
                        "from_receptacle_id": from_id,
                        "to_receptacle": rec_type,
                        "to_receptacle_id": rec_id,
                        "to_parent_type": rec_parent,
                        "relation": rel,
                        "t_pickup": t_pk,
                        "t_put": t,
                        "session": session,
                        "room": room,
                        "scene": scene,
                        "nl": nl,
                        "success": True,
                        "is_correction": is_corr,
                        "evidence_rank": 4,
                    }
                )
                holding = None
            elif ok is False and is_corr and obj_key and rec_type:
                # Physics-failed post-intervention placement: keep habit target as rank-3 correction evidence.
                move_events.append(
                    {
                        "object_key": obj_key,
                        "object_type": obj_type,
                        "from_receptacle": holding["from_receptacle"] if holding else "",
                        "from_receptacle_id": holding["from_receptacle_id"] if holding else "",
                        "to_receptacle": rec_type,
                        "to_receptacle_id": rec_id,
                        "to_parent_type": rec_parent,
                        "relation": rel,
                        "t_pickup": holding["t_pickup"] if holding else t,
                        "t_put": t,
                        "session": session,
                        "room": room,
                        "scene": scene,
                        "nl": nl,
                        "success": False,
                        "is_correction": True,
                        "evidence_rank": 3,
                    }
                )
                holding = None
            # NOTE: on Preference Violation (not corr), holding stays active for the t+2 correction.

        elif act in ("Open", "Close", "ToggleOn", "ToggleOff"):
            tgt_id = parsed["object_id"] or parsed["receptacle_id"]
            tgt_type = parsed["receptacle_type"] or parsed["object_type"]
            if tgt_id:
                if fail_kind == "locked":
                    st_val, rank, conf = "locked", 3, 1.0
                elif ok is True:
                    st_val = {
                        "Open": "open",
                        "Close": "closed",
                        "ToggleOn": "on",
                        "ToggleOff": "off",
                    }[act]
                    rank, conf = 4, 1.0
                else:
                    st_val, rank, conf = fail_kind or "failed", 3, 0.9
                _upsert_state(
                    tgt_id,
                    object_type=tgt_type,
                    kind="receptacle",
                    location=room,
                    receptacle_id=tgt_id,
                    parent_type=parsed["receptacle_parent_type"] or tgt_type,
                    relation="at",
                    status=st_val,
                    t=t,
                    session=session,
                    room=room,
                    scene=scene,
                    action_type=act,
                    evidence_rank=rank,
                    confidence=conf,
                    source="action",
                    pos=pos,
                )

        # VLM passive note sightings (lowest priority; NEVER overwrite action-confirmed states).
        for sg in extract_note_sightings(s.get("note"), s):
            obj_type = sg["object_type"]
            rec_type = sg["receptacle_type"]
            note_key = f"note::{obj_type}"
            # If any action-confirmed object instance of this type exists, do not let notes override it.
            existing = states.get(note_key)
            if existing is None:
                rec = _upsert_state(
                    note_key,
                    object_type=obj_type,
                    kind="object",
                    location=rec_type,
                    receptacle_id="",
                    parent_type=rec_type,
                    relation=sg["rel"],
                    status=sg["state"],
                    t=t,
                    session=session,
                    room=room,
                    scene=scene,
                    action_type="ObserveNote",
                    evidence_rank=1,
                    confidence=sg["confidence"],
                    source=sg["source"],
                    pos=pos,
                )
                rec["alt_locations"][rec_type] = {
                    "count": 1,
                    "last_t": t,
                    "room": room,
                    "scene": scene,
                    "rel": sg["rel"],
                    "confidence": sg["confidence"],
                }
            else:
                alt = existing["alt_locations"].setdefault(
                    rec_type,
                    {
                        "count": 0,
                        "last_t": t,
                        "room": room,
                        "scene": scene,
                        "rel": sg["rel"],
                        "confidence": sg["confidence"],
                    },
                )
                alt["count"] += 1
                alt["last_t"] = t
                alt["room"] = room
                alt["scene"] = scene
                alt["confidence"] = max(alt["confidence"], sg["confidence"])
                existing["seen_count"] = int(existing.get("seen_count", 1)) + 1
                # Prefer non-Floor sightings over Floor clutter; otherwise prefer latest sighting.
                cur_is_floor = existing.get("current_location") == "Floor"
                new_is_floor = rec_type == "Floor"
                if (cur_is_floor and not new_is_floor) or (cur_is_floor == new_is_floor):
                    existing["current_location"] = rec_type
                    existing["receptacle_parent_type"] = rec_type
                    existing["relation"] = sg["rel"]
                    existing["last_t"] = t
                    existing["session"] = session
                    existing["room"] = room
                    existing["scene"] = scene
                    existing["confidence"] = max(
                        float(existing.get("confidence", 0.0)), sg["confidence"]
                    )

    type_buckets: dict[str, list[str]] = defaultdict(list)
    for k, rec in states.items():
        ot = rec.get("object_type") or ""
        if ot:
            type_buckets[ot].append(k)
    type_index: dict[str, list[str]] = {}
    for ot, keys in type_buckets.items():
        type_index[ot] = sorted(
            keys,
            key=lambda k: (
                int(states[k].get("evidence_rank", 0)),
                int(states[k].get("kind") == "object"),
                int(states[k].get("last_t", 0)),
            ),
            reverse=True,
        )
    return states, type_index, move_events


def extract_interaction_failures(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract and deduplicate failed actions and durable interaction constraints."""
    clean = sorted(sanitize_steps(steps), key=lambda s: int(s.get("t", 0)))
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for s in clean:
        act = str(s.get("action_type") or "")
        ok = s.get("success")
        msg = str(s.get("message") or "")
        nl = str(s.get("nl") or "")
        fkind = _classify_failure(act, msg, nl, ok)
        if not fkind:
            continue
        parsed = parse_action_target(act, s.get("target"), nl)
        tgt_id = parsed["receptacle_id"] or parsed["object_id"]
        rec_type = parsed["receptacle_type"] or parsed["object_type"]
        key = (act, tgt_id or rec_type, fkind)
        t = int(s.get("t", 0))
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = {
                "action_type": act,
                "target_id": tgt_id,
                "receptacle_type": rec_type,
                "object_type": parsed["object_type"],
                "failure_kind": fkind,
                "durable": fkind in _DURABLE_FAIL_KINDS,
                "count": 1,
                "first_t": t,
                "last_t": t,
                "session": s.get("session"),
                "room": str(s.get("room") or "room"),
                "scene": str(s.get("scene") or s.get("room") or "room"),
                "nl": nl,
                "message": format_step_feedback(msg, ok),
                "evidence_rank": 3,
            }
        else:
            entry["count"] += 1
            entry["last_t"] = t
            entry["session"] = s.get("session")
            entry["message"] = format_step_feedback(msg, ok)

    return sorted(
        grouped.values(),
        key=lambda f: (int(f["durable"]), int(f["failure_kind"] == "locked"), int(f["last_t"])),
        reverse=True,
    )


def aggregate_owner_habits(
    steps: list[dict[str, Any]],
    correction_chains: list[dict[str, Any]] | None = None,
    move_events: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate owner placement habits, strictly separating verified corrections from routine."""
    clean = sorted(sanitize_steps(steps), key=lambda s: int(s.get("t", 0)))
    chains = (
        correction_chains if correction_chains is not None else extract_correction_chains(clean)
    )
    if move_events is None:
        _, _, moves = extract_object_states(clean)
    else:
        moves = move_events

    ver_buckets: dict[str, dict[str, Any]] = {}
    verified_rejected_all: set[str] = set()
    verified_recs: set[str] = set()

    for c in chains:
        rec = c.get("corrected_receptacle_type") or ""
        rej = c.get("rejected_receptacle_type") or ""
        if rej:
            verified_rejected_all.add(rej)
        if not rec:
            continue
        verified_recs.add(rec)
        b = ver_buckets.setdefault(
            rec,
            {
                "receptacle": rec,
                "parent_types": set(),
                "frequency": 0,
                "confirmed_count": 0,
                "physics_failed_count": 0,
                "objects": [],
                "rejected_receptacles": [],
                "examples": [],
                "last_t": 0,
                "relation": c.get("relation") or "on",
                "source": "verified_correction",
            },
        )
        b["frequency"] += 1
        if c.get("corrected_put_success"):
            b["confirmed_count"] += 1
        elif c.get("physics_failed"):
            b["physics_failed_count"] += 1
        pt = c.get("corrected_parent_type") or ""
        if pt and pt != rec:
            b["parent_types"].add(pt)
        ot = c.get("object_type") or ""
        if ot and ot not in b["objects"]:
            b["objects"].append(ot)
        if rej and rej not in b["rejected_receptacles"]:
            b["rejected_receptacles"].append(rej)
        t_val = int(c.get("t_corrected") or c.get("t_intervention") or 0)
        b["last_t"] = max(b["last_t"], t_val)
        b["examples"].append(
            {
                "object_type": ot,
                "rejected": rej,
                "corrected": rec,
                "t": t_val,
                "session": c.get("session"),
                "room": c.get("room"),
                "physics_failed": bool(c.get("physics_failed")),
            }
        )

    verified_list: list[dict[str, Any]] = []
    for b in sorted(
        ver_buckets.values(), key=lambda x: (x["frequency"], x["last_t"]), reverse=True
    ):
        parents = sorted(b["parent_types"])
        objs_str = ", ".join(b["objects"][:6]) or "items"
        rej_str = ", ".join(b["rejected_receptacles"][:6])
        parent_hint = f" [e.g. on {'/'.join(parents)}]" if parents else ""
        rule = (
            f"Place objects ({objs_str}) {b['relation']} {b['receptacle']}{parent_hint}"
            + (f" — NOT on {rej_str}" if rej_str else "")
            + f" ({b['frequency']} human correction{'s' if b['frequency'] != 1 else ''})"
        )
        verified_list.append(
            {
                "receptacle": b["receptacle"],
                "parent_types": parents,
                "relation": b["relation"],
                "frequency": b["frequency"],
                "confirmed_count": b["confirmed_count"],
                "physics_failed_count": b["physics_failed_count"],
                "objects": b["objects"],
                "rejected_receptacles": b["rejected_receptacles"],
                "examples": b["examples"],
                "last_t": b["last_t"],
                "confidence": min(0.99, 0.75 + 0.08 * b["frequency"]),
                "source": "verified_correction",
                "rule_text": rule,
            }
        )

    # Routine non-correction placements (low-weight background only).
    rout_buckets: dict[str, dict[str, Any]] = {}
    for mv in moves:
        if mv.get("is_correction") or not mv.get("success"):
            continue
        rec = mv.get("to_receptacle") or ""
        if not rec:
            continue
        b = rout_buckets.setdefault(
            rec,
            {
                "receptacle": rec,
                "parent_types": set(),
                "frequency": 0,
                "objects": [],
                "examples": [],
                "last_t": 0,
                "relation": mv.get("relation") or "on",
                "source": "routine",
            },
        )
        b["frequency"] += 1
        pt = mv.get("to_parent_type") or ""
        if pt and pt != rec:
            b["parent_types"].add(pt)
        ot = mv.get("object_type") or ""
        if ot and ot not in b["objects"]:
            b["objects"].append(ot)
        t_val = int(mv.get("t_put", 0))
        b["last_t"] = max(b["last_t"], t_val)
        if len(b["examples"]) < 4:
            b["examples"].append(
                {
                    "object_type": ot,
                    "corrected": rec,
                    "t": t_val,
                    "session": mv.get("session"),
                    "room": mv.get("room"),
                }
            )

    routine_list: list[dict[str, Any]] = []
    for b in sorted(
        rout_buckets.values(), key=lambda x: (x["frequency"], x["last_t"]), reverse=True
    ):
        # Down-weight placements that were explicitly rejected by a human correction.
        conf = (
            0.2
            if (b["receptacle"] in verified_rejected_all and b["receptacle"] not in verified_recs)
            else 0.45
        )
        routine_list.append(
            {
                "receptacle": b["receptacle"],
                "parent_types": sorted(b["parent_types"]),
                "relation": b["relation"],
                "frequency": b["frequency"],
                "objects": b["objects"],
                "examples": b["examples"],
                "last_t": b["last_t"],
                "confidence": conf,
                "source": "routine",
            }
        )
    return {"verified": verified_list, "routine": routine_list}


def _text_vector(text: str, dim: int = DEFAULT_TEXT_VEC_DIM) -> np.ndarray:
    """Deterministic unit-norm bag-of-hash vector for offline/no-embedding indexing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec


def _normalize_positions(steps: list[dict[str, Any]]) -> np.ndarray:
    if not steps:
        return np.zeros((0, 3), dtype=np.float64)
    raw = []
    for s in steps:
        p = s.get("pos") if isinstance(s.get("pos"), dict) else {}
        vals = []
        for ax in ("x", "y", "z"):
            v = p.get(ax, 0.0)
            fv = float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0
            vals.append(fv)
        raw.append(vals)
    xs = np.asarray(raw, dtype=np.float64)
    lo = xs.min(axis=0)
    hi = xs.max(axis=0)
    normed = (xs - lo) / np.maximum(hi - lo, 1e-6)
    return np.clip(normed, 0.0, 1.0)


def _clean_vector(vec: Any, dim: int) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] != dim:
        raise ValueError(f"Expected vector dim {dim}, got {arr.shape[0]}")
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return [float(x) for x in arr.tolist()]


_VALID_SCALE_LEVELS = frozenset({"patch", "frame", "sequence"})
_SCALE_LEVEL_ALIAS = {"object": "patch", "failure": "patch", "habit": "sequence"}


def _canonical_scale_level(scale_level: str | None) -> str:
    s = str(scale_level or "patch").strip().lower()
    if s in _VALID_SCALE_LEVELS:
        return s
    return _SCALE_LEVEL_ALIAS.get(s, "patch")


class LociIndexV2:
    """In-memory LOCI v2 index backed by loci-stdb==0.6.0 with explicit record overwrite."""

    def __init__(
        self,
        *,
        vector_size: int,
        has_embeddings: bool,
        steps: list[dict[str, Any]],
        states: dict[str, dict[str, Any]],
        type_index: dict[str, list[str]],
        move_events: list[dict[str, Any]],
        correction_chains: list[dict[str, Any]],
        failures: list[dict[str, Any]],
        habits: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.vector_size = int(vector_size)
        self.has_embeddings = bool(has_embeddings)
        self.steps = steps
        self.states = states
        self.type_index = type_index
        self.move_events = move_events
        self.correction_chains = correction_chains
        self.failures = failures
        self.habits = habits
        self.point_ids: dict[str, str] = {}
        # Always decay_lambda=0.0 because loci-stdb query_scored() uses wall-clock time.time().
        self.client = LocalLociClient(
            vector_size=self.vector_size,
            distance="cosine",
            decay_lambda=0.0,
            epoch_size_ms=10_000_000,
        )

    def upsert_record(
        self,
        key: str,
        vector: Any,
        x: float,
        y: float,
        z: float,
        timestamp_ms: int,
        scene_id: str,
        scale_level: str,
        confidence: float,
        metadata: dict[str, Any],
        flat_payload: dict[str, Any],
    ) -> str:
        """Insert a new record or overwrite an existing logical key in-place via store.upsert."""
        cx = float(min(1.0, max(0.0, x if math.isfinite(x) else 0.0)))
        cy = float(min(1.0, max(0.0, y if math.isfinite(y) else 0.0)))
        cz = float(min(1.0, max(0.0, z if math.isfinite(z) else 0.0)))
        ts = max(0, int(timestamp_ms))
        conf = float(min(1.0, max(0.0, confidence)))
        clean_vec = _clean_vector(vector, self.vector_size)
        canon_scale = _canonical_scale_level(scale_level)

        if key in self.point_ids:
            pid = self.point_ids[key]
            existing = self.client.store.retrieve(COLLECTION_NAME, [pid])
            merged: dict[str, Any] = {}
            if existing and isinstance(existing[0], dict):
                old_p = existing[0].get("payload")
                if isinstance(old_p, dict):
                    merged.update(old_p)
            merged.update(
                {
                    "x": cx,
                    "y": cy,
                    "z": cz,
                    "timestamp_ms": ts,
                    "scene_id": str(scene_id or ""),
                    "scale_level": canon_scale,
                    "confidence": conf,
                    "metadata": dict(metadata),
                }
            )
            merged.update(flat_payload)
            self.client.store.upsert(
                COLLECTION_NAME,
                [{"id": pid, "vector": clean_vec, "payload": merged}],
            )
            return pid

        pid = self.client.insert(
            WorldState(
                x=cx,
                y=cy,
                z=cz,
                timestamp_ms=ts,
                vector=clean_vec,
                scene_id=str(scene_id or ""),
                scale_level=canon_scale,
                confidence=conf,
                metadata=dict(metadata),
            )
        )
        self.point_ids[key] = pid
        if flat_payload:
            self.client.store.set_payload(COLLECTION_NAME, pid, dict(flat_payload))
        return pid

    def _scroll_kind(
        self, record_kind: str, extra_filter: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        pf: dict[str, Any] = {"record_kind": record_kind}
        if extra_filter:
            pf.update(extra_filter)
        lim = max(1024, len(self.point_ids) + 32)
        rows = self.client.store.scroll(COLLECTION_NAME, payload_filter=pf, limit=lim)
        out = []
        for row in rows or []:
            payload = row.get("payload") if isinstance(row, dict) else None
            if isinstance(payload, dict):
                out.append(payload)
        return out

    def get_object_states(
        self,
        query_objs: list[str] | None = None,
        *,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Query latest object/receptacle state records from loci-stdb via flat payload filter."""
        payloads = self._scroll_kind("object_state", {"is_latest": True})
        qnorms = {_alpha_lower(o) for o in (query_objs or []) if _alpha_lower(o)}

        def _match_score(p: dict[str, Any]) -> int:
            if not qnorms:
                return 0
            ot = _alpha_lower(str(p.get("object_type") or ""))
            if ot in qnorms:
                return 2
            if any(q in ot or ot in q for q in qnorms if ot and len(q) >= 3):
                return 1
            return 0

        ranked = sorted(
            payloads,
            key=lambda p: (
                _match_score(p),
                int(p.get("evidence_rank", 0)),
                int((p.get("metadata") or {}).get("state", {}).get("kind") == "object"),
                int(p.get("step_t", 0)),
            ),
            reverse=True,
        )
        out: list[dict[str, Any]] = []
        for p in ranked[: max(0, int(limit))]:
            st = (p.get("metadata") or {}).get("state")
            if isinstance(st, dict):
                out.append(dict(st))
        return out

    def get_habits(self, query_objs: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return verified and routine owner-habit rules stored in loci-stdb."""
        payloads = self._scroll_kind("habit", {"is_latest": True})
        qnorms = {_alpha_lower(o) for o in (query_objs or []) if _alpha_lower(o)}
        verified: list[dict[str, Any]] = []
        routine: list[dict[str, Any]] = []
        for p in payloads:
            h = (p.get("metadata") or {}).get("habit")
            if not isinstance(h, dict):
                continue
            if p.get("action_type") == "verified_habit":
                verified.append(dict(h))
            else:
                routine.append(dict(h))

        def _hkey(h: dict[str, Any]) -> tuple[int, int, int]:
            hit = 0
            if qnorms:
                objs = {_alpha_lower(o) for o in h.get("objects", [])}
                hit = int(bool(qnorms & objs))
            return (hit, int(h.get("frequency", 0)), int(h.get("last_t", 0)))

        verified.sort(key=_hkey, reverse=True)
        routine.sort(key=_hkey, reverse=True)
        return {"verified": verified, "routine": routine}

    def get_failures(
        self,
        query_objs: list[str] | None = None,
        *,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Query deduplicated interaction failures from loci-stdb."""
        payloads = self._scroll_kind("failure", {"is_latest": True})
        qnorms = {_alpha_lower(o) for o in (query_objs or []) if _alpha_lower(o)}

        def _fkey(p: dict[str, Any]) -> tuple[int, int, int, int]:
            f = (p.get("metadata") or {}).get("failure") or {}
            text_norm = _alpha_lower(
                f"{f.get('object_type', '')} {f.get('receptacle_type', '')} {f.get('target_id', '')}"
            )
            hit = int(any(q in text_norm for q in qnorms)) if qnorms else 0
            return (
                hit,
                int(bool(f.get("durable"))),
                int(f.get("failure_kind") == "locked"),
                int(p.get("step_t", 0)),
            )

        ranked = sorted(payloads, key=_fkey, reverse=True)
        out: list[dict[str, Any]] = []
        for p in ranked[: max(0, int(limit))]:
            f = (p.get("metadata") or {}).get("failure")
            if isinstance(f, dict):
                out.append(dict(f))
        return out


def build_index(
    steps: list[dict[str, Any]],
    img: np.ndarray | None = None,
    instruction: str = "",
) -> LociIndexV2:
    """Build a LOCI v2 index from sanitized observation steps and optional embeddings."""
    clean = sanitize_steps(steps)
    has_emb = (
        img is not None
        and hasattr(img, "shape")
        and len(img.shape) == 2
        and img.shape[0] == len(clean)
        and img.shape[1] > 0
    )
    vec_dim = int(img.shape[1]) if has_emb else DEFAULT_TEXT_VEC_DIM

    chains = extract_correction_chains(clean)
    states, type_index, move_events = extract_object_states(clean)
    failures = extract_interaction_failures(clean)
    habits = aggregate_owner_habits(clean, correction_chains=chains, move_events=move_events)

    idx = LociIndexV2(
        vector_size=vec_dim,
        has_embeddings=has_emb,
        steps=clean,
        states=states,
        type_index=type_index,
        move_events=move_events,
        correction_chains=chains,
        failures=failures,
        habits=habits,
    )

    coords = _normalize_positions(clean)
    t_to_pos = {int(s["t"]): coords[i] for i, s in enumerate(clean)}
    t_to_idx = {int(s["t"]): i for i, s in enumerate(clean)}

    # 1. Insert frame records.
    for i, s in enumerate(clean):
        t = int(s["t"])
        if has_emb:
            vec = img[i]
        else:
            vec = _text_vector(
                f"{s.get('room', '')} {s.get('action_type', '')} {s.get('target', '')} "
                f"{s.get('nl', '')} {s.get('note', '')}",
                dim=vec_dim,
            )
        p = coords[i]
        idx.upsert_record(
            f"frame::{t}",
            vec,
            float(p[0]),
            float(p[1]),
            float(p[2]),
            1000 * (t + 1),
            str(s.get("scene") or s.get("room") or ""),
            "frame",
            1.0 if s.get("success") is not False else 0.9,
            {"t": t},
            {
                "record_kind": "frame",
                "is_latest": True,
                "object_key": f"frame::{t}",
                "object_type": "",
                "receptacle": "",
                "room": str(s.get("room") or ""),
                "step_t": t,
                "evidence_rank": 4 if s.get("action_type") in ("PickUp", "PutObject") else 2,
                "action_type": str(s.get("action_type") or ""),
                "target_id": str(s.get("target") or ""),
            },
        )

    # 2. Insert/overwrite latest object & receptacle state records.
    for obj_key, st in states.items():
        t = int(st.get("last_t", 0))
        if has_emb and t in t_to_idx:
            vec = img[t_to_idx[t]]
        else:
            vec = _text_vector(
                f"{st.get('object_type', '')} {st.get('current_location', '')} "
                f"{st.get('receptacle_id', '')} {st.get('state', '')}",
                dim=vec_dim,
            )
        p = t_to_pos.get(t, np.array([0.5, 0.5, 0.5], dtype=np.float64))
        idx.upsert_record(
            f"state::{obj_key}",
            vec,
            float(p[0]),
            float(p[1]),
            float(p[2]),
            1000 * (t + 1),
            str(st.get("scene") or st.get("room") or ""),
            "patch",
            float(st.get("confidence", 0.5)),
            {"state": st},
            {
                "record_kind": "object_state",
                "is_latest": True,
                "object_key": obj_key,
                "object_type": str(st.get("object_type") or ""),
                "receptacle": str(st.get("current_location") or ""),
                "room": str(st.get("room") or ""),
                "step_t": t,
                "evidence_rank": int(st.get("evidence_rank", 1)),
                "action_type": str(st.get("last_action") or ""),
                "target_id": str(st.get("receptacle_id") or obj_key),
            },
        )

    # 3. Insert verified & routine owner-habit records.
    for hkind, hlist in (
        ("verified_habit", habits["verified"]),
        ("routine_habit", habits["routine"]),
    ):
        for h in hlist:
            t = int(h.get("last_t", 0))
            if has_emb and t in t_to_idx:
                vec = img[t_to_idx[t]]
            else:
                vec = _text_vector(
                    f"{h.get('receptacle', '')} {' '.join(h.get('objects', []))}", dim=vec_dim
                )
            p = t_to_pos.get(t, np.array([0.5, 0.5, 0.5], dtype=np.float64))
            idx.upsert_record(
                f"habit::{hkind}::{h['receptacle']}",
                vec,
                float(p[0]),
                float(p[1]),
                float(p[2]),
                1000 * (t + 1),
                "",
                "sequence",
                float(h.get("confidence", 0.5)),
                {"habit": h},
                {
                    "record_kind": "habit",
                    "is_latest": True,
                    "object_key": f"habit::{hkind}::{h['receptacle']}",
                    "object_type": ",".join(h.get("objects", [])[:5]),
                    "receptacle": str(h.get("receptacle") or ""),
                    "room": "",
                    "step_t": t,
                    "evidence_rank": 4 if hkind == "verified_habit" else 2,
                    "action_type": hkind,
                    "target_id": str(h.get("receptacle") or ""),
                },
            )

    # 4. Insert deduplicated failure / constraint records.
    for f in failures:
        t = int(f.get("last_t", 0))
        if has_emb and t in t_to_idx:
            vec = img[t_to_idx[t]]
        else:
            vec = _text_vector(
                f"{f.get('action_type', '')} {f.get('target_id', '')} {f.get('failure_kind', '')}",
                dim=vec_dim,
            )
        p = t_to_pos.get(t, np.array([0.5, 0.5, 0.5], dtype=np.float64))
        fkey = f"failure::{f['action_type']}::{f['target_id'] or f['receptacle_type']}::{f['failure_kind']}"
        idx.upsert_record(
            fkey,
            vec,
            float(p[0]),
            float(p[1]),
            float(p[2]),
            1000 * (t + 1),
            str(f.get("scene") or f.get("room") or ""),
            "patch",
            1.0 if f.get("durable") else 0.7,
            {"failure": f},
            {
                "record_kind": "failure",
                "is_latest": True,
                "object_key": fkey,
                "object_type": str(f.get("object_type") or ""),
                "receptacle": str(f.get("receptacle_type") or ""),
                "room": str(f.get("room") or ""),
                "step_t": t,
                "evidence_rank": int(f.get("evidence_rank", 3)),
                "action_type": str(f.get("action_type") or ""),
                "target_id": str(f.get("target_id") or ""),
            },
        )
    _ = instruction  # accepted for API symmetry; index itself stays instruction-agnostic
    return idx


def _spatial_cell(step: dict[str, Any]) -> tuple[str, int, int, int]:
    p = step.get("pos") if isinstance(step.get("pos"), dict) else {}
    return (
        str(step.get("scene") or step.get("room") or ""),
        int(round(float(p.get("x", 0.0) or 0.0) * 2)),
        int(round(float(p.get("z", 0.0) or 0.0) * 2)),
        int(round(float(step.get("rot") or 0.0) / 90.0)) % 4,
    )


def retrieve_keyframes(
    index: LociIndexV2,
    steps: list[dict[str, Any]],
    img: np.ndarray | None,
    q: np.ndarray | None,
    instruction: str,
    *,
    k: int = K_FULL,
) -> list[dict[str, Any]]:
    """Deterministic chronological keyframe selection using loci-stdb + structured priorities."""
    clean = (
        index.steps
        if (index is not None and (steps is None or steps is index.steps))
        else sanitize_steps(steps)
    )
    limit = max(0, min(int(k), MAX_HISTORICAL_IMAGES, len(clean)))
    if limit == 0:
        return []

    by_t = {int(s["t"]): s for s in clean}
    objs, _ = query_terms_from_instruction(instruction)
    qnorms = [_alpha_lower(o) for o in objs if _alpha_lower(o)]
    max_t = max(int(s["t"]) for s in clean) + 1

    # Visual similarity scores from loci-stdb frame records.
    sim_by_t: dict[int, float] = {}
    if index is not None and index.has_embeddings and q is not None and img is not None:
        q_arr = np.asarray(q, dtype=np.float32).reshape(-1)
        if q_arr.shape[0] == index.vector_size:
            hits = index.client.query_scored(
                _clean_vector(q_arr, index.vector_size),
                limit=len(clean),
                _extra_payload_filter={"record_kind": "frame"},
            )
            for h in hits:
                st_t = h.state.metadata.get("t")
                if st_t is not None:
                    sim_by_t[int(st_t)] = float(h.score)
    raw_sims = np.array([sim_by_t.get(int(s["t"]), 0.0) for s in clean], dtype=np.float64)
    std = float(raw_sims.std())
    z_map = {
        int(s["t"]): float((raw_sims[i] - raw_sims.mean()) / (std + 1e-6)) if std > 1e-8 else 0.0
        for i, s in enumerate(clean)
    }

    def _step_obj_hits(s: dict[str, Any]) -> tuple[bool, bool]:
        if not qnorms:
            return False, False
        parsed = parse_action_target(s.get("action_type"), s.get("target"), s.get("nl"))
        act_tokens = _alpha_lower(
            f"{parsed.get('object_type', '')} {s.get('target', '')} {s.get('nl', '')} {s.get('message', '')}"
        )
        in_act = any(o in act_tokens for o in qnorms)
        note_norm = _alpha_lower(str(s.get("note") or ""))
        facts = s.get("note_facts") or []
        fact_norm = _alpha_lower(
            " ".join(str(f.get("object") or "") for f in facts if isinstance(f, dict))
        )
        in_note = any(o in note_norm or o in fact_norm for o in qnorms)
        return in_act, in_note

    durable_ts = {int(f["last_t"]) for f in (index.failures if index else []) if f.get("durable")}
    corr_ts = [
        int(c["t_corrected"])
        for c in sorted(
            index.correction_chains if index else [],
            key=lambda x: int(x.get("t_corrected") or 0),
            reverse=True,
        )
        if c.get("t_corrected") is not None and int(c["t_corrected"]) in by_t
    ]

    def _score(s: dict[str, Any]) -> tuple[float, int]:
        t = int(s["t"])
        in_act, in_note = _step_obj_hits(s)
        is_dur = t in durable_ts
        sc = (
            z_map.get(t, 0.0)
            + (2.0 if in_act else 0.0)
            + (1.6 if in_note else 0.0)
            + (0.9 * (t / max_t) if (in_act or in_note) else 0.0)
            + (0.7 if is_dur else 0.0)
            + (0.5 if t in corr_ts else 0.0)
        )
        return (sc, t)

    chosen: list[dict[str, Any]] = []
    chosen_t: set[int] = set()
    cells: set[tuple[str, int, int, int]] = set()

    def _add(t: int) -> None:
        if len(chosen) >= limit or t in chosen_t or t not in by_t:
            return
        st = by_t[t]
        chosen.append(st)
        chosen_t.add(t)
        cells.add(_spatial_cell(st))

    # Priority 1: latest target-object move / PutObject (and its PickUp if space permits).
    if index is not None and qnorms:
        target_moves = [
            mv for mv in index.move_events if _alpha_lower(mv.get("object_type", "")) in qnorms
        ]
        if target_moves:
            latest_mv = sorted(target_moves, key=lambda m: int(m.get("t_put", 0)))[-1]
            _add(int(latest_mv["t_put"]))
            if len(target_moves) >= 2 and limit >= 4:
                _add(int(sorted(target_moves, key=lambda m: int(m.get("t_put", 0)))[-2]["t_put"]))
            if (
                latest_mv.get("t_pickup") is not None
                and latest_mv["t_pickup"] != latest_mv["t_put"]
                and limit >= 5
            ):
                _add(int(latest_mv["t_pickup"]))

    # Priority 2: HumanIntervention corrected PutObject frames (up to 3 when k>=5, 2 when k<=4).
    max_corr_slots = min(3 if limit >= 5 else 2, max(1, limit - 1))
    for ct in corr_ts[:max_corr_slots]:
        _add(ct)

    # Priority 3: Durable failure frames (locked containers / preference violations).
    locked_ts = [
        int(f["last_t"])
        for f in (index.failures if index else [])
        if f.get("failure_kind") == "locked"
    ]
    for lt in locked_ts[:2]:
        _add(lt)
    other_dur = [
        int(f["last_t"])
        for f in (index.failures if index else [])
        if f.get("durable") and int(f["last_t"]) not in chosen_t
    ]
    for dt in other_dur[:1]:
        _add(dt)

    # Priority 4: Fill remaining slots by score with spatial-heading dedup, then without.
    ranked = sorted(clean, key=_score, reverse=True)
    for st in ranked:
        if len(chosen) >= limit:
            break
        t = int(st["t"])
        if t in chosen_t or _spatial_cell(st) in cells:
            continue
        _add(t)
    for st in ranked:
        if len(chosen) >= limit:
            break
        _add(int(st["t"]))

    return sorted(chosen[:limit], key=lambda s: int(s["t"]))


def _fit_lines(header: str, lines: list[str], max_chars: int) -> str:
    if not lines or max_chars <= len(header) + 4:
        return ""
    buf = [header]
    used = len(header)
    for ln in lines:
        add = len(ln) + 1
        if used + add > max_chars:
            break
        buf.append(ln)
        used += add
    return "\n".join(buf) if len(buf) > 1 else ""


def render_state_table(
    states: list[dict[str, Any]],
    *,
    max_chars: int = 3500,
    compact: bool = False,
) -> str:
    """Render structured object-state table distinguishing CURRENT vs PRIOR (STALE)."""
    if not states or max_chars <= 40:
        return ""
    action_confirmed_types = {
        str(st.get("object_type") or "")
        for st in states
        if st.get("kind", "object") == "object" and int(st.get("evidence_rank", 1)) >= 3
    }
    lines: list[str] = []
    for st in states:
        obj = st.get("object_type") or st.get("object_key") or "?"
        key = str(st.get("object_key") or "")
        kind = st.get("kind", "object")
        loc = st.get("current_location") or "?"
        rec_id = st.get("receptacle_id") or ""
        parent = st.get("receptacle_parent_type") or ""
        rel = st.get("relation") or "on"
        t = st.get("last_t", 0)
        sess = st.get("session", 0)
        room = st.get("room") or ""
        rank = int(st.get("evidence_rank", 1))
        src = st.get("source") or ("action" if rank >= 3 else "note")

        if kind == "object" and rank < 3 and obj in action_confirmed_types:
            continue

        if kind == "receptacle":
            stat = str(st.get("state") or "").upper()
            sid = _short_id(key)
            label = f"{obj} ({sid})" if sid and sid != obj else obj
            if stat in ("LOCKED", "OPEN", "CLOSED", "ON", "OFF"):
                lines.append(f"- [{src}] {label}: {stat} (s{sess} t={t}, {room})")
            continue

        if rank >= 3:
            tag = "corr" if src == "correction" else "action"
            id_part = f" ({_short_id(key)})" if not compact and key != obj else ""
            rec_part = f"{loc}"
            if parent and parent != loc:
                rec_part += f" [{parent}]"
            if not compact and rec_id and rec_id != loc:
                rec_part += f" ({_short_id(rec_id)})"
            if loc == "held_by_agent":
                line = f"- [{tag}] {obj}{id_part} CURRENT: held by agent (s{sess} t={t})"
            else:
                line = f"- [{tag}] {obj}{id_part} CURRENT: {rel} {rec_part} (s{sess} t={t}, {room})"
            priors = st.get("prior_locations") or []
            if priors:
                stale_txt = ", ".join(
                    f"{p.get('receptacle', '?')}(t={p.get('t', 0)})" for p in priors[-2:]
                )
                line += f" | PRIOR (STALE — do not go): {stale_txt}"
            lines.append(line)
        else:
            alts = st.get("alt_locations") or {}
            if alts:
                ordered = sorted(
                    alts.items(),
                    key=lambda kv: (kv[0] != "Floor", int(kv[1].get("last_t", 0))),
                    reverse=True,
                )
                loc_parts = [
                    f"{rc}(t={info.get('last_t', 0)}"
                    + (f",x{info['count']}" if info.get("count", 1) > 1 else "")
                    + ")"
                    for rc, info in ordered[: (2 if compact else 4)]
                ]
                lines.append(f"- [note] {obj} seen {rel}: {', '.join(loc_parts)} ({room})")
            else:
                lines.append(f"- [note] {obj} seen {rel} {loc} (s{sess} t={t}, {room})")
    return _fit_lines(
        "OBJECT STATES (priority: action/correction > note; CURRENT overwrites PRIOR):",
        lines,
        max_chars,
    )


def render_habit_rules(
    habits: dict[str, list[dict[str, Any]]],
    *,
    max_chars: int = 1800,
) -> str:
    """Render verified owner-habit rules prominently above low-weight routine placements."""
    if not habits or max_chars <= 40:
        return ""
    verified = habits.get("verified") or []
    routine = habits.get("routine") or []
    if not verified and not routine:
        return ""
    lines: list[str] = []
    for h in verified:
        lines.append(f"- VERIFIED: {h.get('rule_text') or h.get('receptacle')}")
    if routine:
        top_r = routine[:4]
        r_str = "; ".join(
            f"{r['receptacle']} x{r['frequency']} ({','.join(r.get('objects', [])[:3])})"
            for r in top_r
        )
        lines.append(f"- Routine (low confidence background): {r_str}")
    return _fit_lines("OWNER HABITS (follow VERIFIED human-correction rules):", lines, max_chars)


def render_failures(
    failures: list[dict[str, Any]],
    *,
    max_chars: int = 1200,
) -> str:
    """Render known history interaction failures and locked containers."""
    if not failures or max_chars <= 40:
        return ""
    durable = [f for f in failures if f.get("durable")]
    others = [
        f
        for f in failures
        if not f.get("durable") and f.get("failure_kind") != "blocked_navigation"
    ]
    lines: list[str] = []
    for f in durable + others:
        fk = str(f.get("failure_kind") or "failed").upper()
        act = f.get("action_type") or ""
        tgt = f.get("target_id") or f.get("receptacle_type") or "?"
        sid = _short_id(tgt)
        rec = f.get("receptacle_type") or ""
        parent_t = normalize_type(tgt)
        extra = f" [{rec}]" if rec and rec != sid and rec != parent_t else ""
        cnt = f" x{f['count']}" if int(f.get("count", 1)) > 1 else ""
        if f.get("failure_kind") == "locked":
            hint = " — DO NOT retry; choose a different openable container"
        elif f.get("failure_kind") == "preference_violation":
            hint = f" — rejected habit placement ({f.get('object_type') or 'item'})"
        else:
            hint = f" — {str(f.get('message') or '')[:90]}"
        lines.append(
            f"- {fk}: {act} {sid}{extra}{cnt} (s{f.get('session', 0)} t={f.get('last_t', 0)}, {f.get('room', '')}){hint}"
        )
    return _fit_lines("KNOWN FAILURES / DO NOT REPEAT:", lines, max_chars)


def render_keyframe_notes(
    keyframes: list[dict[str, Any]],
    *,
    max_chars: int = 2000,
    compact: bool = False,
) -> str:
    """Render concise chronological captions aligned with attached historical keyframes."""
    if not keyframes or max_chars <= 40:
        return ""
    note_cap = 95 if compact else 180
    lines: list[str] = []
    for kf in keyframes:
        t = kf.get("t", 0)
        sess = kf.get("session", 0)
        room = kf.get("room") or ""
        act = kf.get("action_type") or ""
        parsed = parse_action_target(act, kf.get("target"), kf.get("nl"))
        tgt = (
            parsed.get("receptacle_type")
            or parsed.get("object_type")
            or _short_id(str(kf.get("target") or ""))
        )
        if act == "PutObject" and parsed.get("object_type"):
            action_str = f"Put {parsed['object_type']} {parsed['relation']} {tgt}"
        elif act == "PickUp" and parsed.get("object_type"):
            action_str = f"PickUp {parsed['object_type']}"
        else:
            action_str = f"{act} {tgt}".strip()
        fb = format_step_feedback(kf.get("message"), kf.get("success"))
        # Replace raw pipe-delimited IDs with semantic label so downstream strip_object_ids keeps subparts.
        fb = re.sub(r"[A-Za-z0-9_]+(?:\|[A-Za-z0-9_+.-]+)+", tgt or "target", fb)
        if len(fb) > 95:
            fb = fb[:92] + "..."
        note = re.sub(r"\s+", " ", str(kf.get("note") or "")).strip()
        if len(note) > note_cap:
            note = note[: note_cap - 3] + "..."
        parts = [f"- t={t} s{sess} {room}: {action_str}"]
        if fb:
            parts.append(f"-> {fb}")
        if note:
            parts.append(f"| note: {note}")
        lines.append(" ".join(parts))
    return _fit_lines("RETRIEVED KEYFRAMES (chronological):", lines, max_chars)


_VISIBLE_SUFFIX_RE = re.compile(r"\s+was visible in the field of view\.?$", re.IGNORECASE)


def render_observation_notes(
    notes: list[dict[str, Any]] | None,
    focus_objs: list[str] | None = None,
    *,
    max_chars: int = 1200,
) -> str:
    """Render the planner-visible ``observation_note`` lines, deduplicated per room.

    These notes are part of the benchmark's model-visible history (the full
    context arm receives them verbatim). They are passed in at observation time
    only and never enter the index, the retriever or the guard. Notes naming a
    target of the instruction come first so truncation cannot drop them.
    """
    if not notes or max_chars <= 40:
        return ""
    merged: dict[tuple[str, str], dict[str, int]] = {}
    for n in notes:
        text = _VISIBLE_SUFFIX_RE.sub("", str(n.get("text") or "").strip())
        text = re.sub(r"^The\s+", "", text)
        if not text:
            continue
        key = (str(n.get("room") or "room"), text)
        entry = merged.setdefault(key, {"count": 0, "t": 0, "order": len(merged)})
        entry["count"] += 1
        entry["t"] = max(entry["t"], int(n.get("t", 0) or 0))
    wanted = [o.lower() for o in (focus_objs or []) if o]

    def _rank(item: tuple[tuple[str, str], dict[str, int]]) -> tuple[int, int]:
        (_, text), entry = item
        hit = any(re.search(rf"\b{re.escape(o)}\b", text, re.IGNORECASE) for o in wanted)
        return (0 if hit else 1, entry["order"])

    lines = []
    for (room, text), entry in sorted(merged.items(), key=_rank):
        times = f", x{entry['count']}" if entry["count"] > 1 else ""
        lines.append(f"- {room}: {text} (t={entry['t']}{times})")
    return _fit_lines(
        "OBSERVATION NOTES (sightings recorded during exploration; prefer over VLM [note] "
        "entries, a later [action]/[corr] CURRENT entry overrides):",
        lines,
        max_chars,
    )


def build_memory_block(
    arm: str,
    index: LociIndexV2,
    steps: list[dict[str, Any]],
    img: np.ndarray | None,
    q: np.ndarray | None,
    instruction: str,
    *,
    k_full: int = K_FULL,
    k_compact: int = K_COMPACT,
    max_compact_memory_tokens: int = DEFAULT_MAX_COMPACT_MEMORY_TOKENS,
    observation_notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build prompt-injectable structured memory context block + retrieved keyframes."""
    compact = arm == "loci_v2_compact"
    k = min(int(k_compact if compact else k_full), MAX_HISTORICAL_IMAGES)
    clean_steps = index.steps if steps is None else sanitize_steps(steps)
    objs, _ = query_terms_from_instruction(instruction)

    keyframes = retrieve_keyframes(index, clean_steps, img, q, instruction, k=k)
    states = index.get_object_states(objs, limit=40 if not compact else 28)
    habits = index.get_habits(objs)
    failures = index.get_failures(objs, limit=12 if not compact else 8)

    # Filter routine noise when verified habits exist in compact mode.
    if compact and habits.get("verified"):
        habits = {"verified": habits["verified"], "routine": habits.get("routine", [])[:2]}

    header = f"{RETRIEVED_HEADER} LOCI v2 ({arm}) structured memory:"
    if objs:
        header += f"\nFocus target(s): {', '.join(objs)}"

    if compact:
        max_chars = max(120, int(max_compact_memory_tokens * 3.5))
        # Only compact renders notes: the other arms already carry them in the raw log.
        obs_sec = render_observation_notes(
            observation_notes, objs, max_chars=min(1200, int(max_chars * 0.3))
        )
        rem = max_chars - len(header) - len(obs_sec) - 8
        habit_sec = render_habit_rules(habits, max_chars=min(1400, int(rem * 0.28)))
        fail_sec = render_failures(failures, max_chars=min(1100, int(rem * 0.22)))
        # Prioritize instruction-matched & action-confirmed states before passive notes.
        rem_after_hf = max(0, rem - len(habit_sec) - len(fail_sec) - 4)
        kf_budget = min(1400, int(rem_after_hf * 0.32))
        state_budget = max(0, rem_after_hf - kf_budget - 4)
        state_sec = render_state_table(states, max_chars=state_budget, compact=True)
        kf_sec = render_keyframe_notes(
            keyframes,
            max_chars=max(
                0,
                max_chars
                - len(header)
                - len(obs_sec)
                - len(habit_sec)
                - len(fail_sec)
                - len(state_sec)
                - 10,
            ),
            compact=True,
        )
        sections = [s for s in (obs_sec, habit_sec, fail_sec, state_sec, kf_sec) if s]
        description = "\n\n".join([header] + sections)
        # Hard invariant: trim lowest-priority sections if conservative estimate exceeds budget.
        while estimate_tokens(description) > max_compact_memory_tokens and sections:
            sections = sections[:-1]
            description = "\n\n".join([header] + sections)
        if estimate_tokens(description) > max_compact_memory_tokens:
            description = description[: max(0, int(max_compact_memory_tokens * 3.5))]
    else:
        obs_sec = ""
        habit_sec = render_habit_rules(habits, max_chars=1800)
        fail_sec = render_failures(failures, max_chars=1200)
        state_sec = render_state_table(states, max_chars=3500, compact=False)
        kf_sec = render_keyframe_notes(keyframes, max_chars=2000, compact=False)
        sections = [s for s in (habit_sec, fail_sec, state_sec, kf_sec) if s]
        description = "\n\n".join([header] + sections)

    sec_tokens = {
        "habits": estimate_tokens(habit_sec),
        "failures": estimate_tokens(fail_sec),
        "states": estimate_tokens(state_sec),
        "keyframes": estimate_tokens(kf_sec),
        "observations": estimate_tokens(obs_sec),
    }
    mem_tokens = estimate_tokens(description)
    return {
        "context_block": {
            "session_name": f"loci_v2_{arm}",
            "description": description,
            "total_steps": len(clean_steps),
            "steps": [],
        },
        "keyframes": keyframes,
        "retrieved_t": [int(kf["t"]) for kf in keyframes],
        "memory_tokens_est": mem_tokens,
        "stats": {
            "arm": arm,
            "compact": compact,
            "k": k,
            "n_states": len(index.states),
            "n_moves": len(index.move_events),
            "n_verified_habits": len(index.habits.get("verified", [])),
            "n_routine_habits": len(index.habits.get("routine", [])),
            "n_failures": len(index.failures),
            "n_keyframes": len(keyframes),
            "memory_chars": len(description),
            "budget_tokens": max_compact_memory_tokens if compact else None,
            "budget_ok": (mem_tokens <= max_compact_memory_tokens) if compact else True,
            "section_tokens": sec_tokens,
        },
    }


def _guard_target_key(target: str | None) -> str:
    """Case-insensitive exact target key preserving instance suffixes like _1 vs _7."""
    if not target:
        return ""
    return re.sub(r"\s+", "", str(target).strip()).lower()


def _extract_action_keys(action_dict: dict[str, Any] | None) -> tuple[str, list[str], str]:
    if not isinstance(action_dict, dict):
        return "", [], ""
    act = str(action_dict.get("action_type") or action_dict.get("action") or "").strip()
    raw_t = str(action_dict.get("target") or "").strip()
    raw_lbl = str(action_dict.get("target_label") or "").strip()
    raw_oid = str(action_dict.get("objectId") or action_dict.get("object_id") or "").strip()
    keys = []
    for cand in (raw_t, raw_lbl, raw_oid):
        k = _guard_target_key(cand)
        if k and k not in keys:
            keys.append(k)
    display = raw_lbl or raw_t or raw_oid
    return act, keys, display


class ProbeGuard:
    """Observable-only anti-loop and interaction-state guard applied during probe execution."""

    def __init__(
        self,
        enabled: bool = True,
        action_filter: bool = True,
        known_failures: list[dict[str, Any]] | None = None,
        seed_history_states: list[dict[str, Any]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.action_filter = bool(action_filter)
        self.failed_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        self.failed_put_by_held: dict[tuple[str, str], dict[str, Any]] = {}
        self.hard_blocked_pairs: set[tuple[str, str]] = set()
        self.needs_nav_pairs: set[tuple[str, str]] = set()
        self.receptacle_states: dict[str, str] = {}
        self.receptacle_display: dict[str, str] = {}
        self.critical_error_targets: set[str] = set()
        self.holding_object: str | None = None
        self.current_nav_target: str | None = None
        self.current_nav_display: str | None = None
        self.recent_actions: list[tuple[str, str, str, Any]] = []
        self.cycle_blocked_pairs: set[tuple[str, str]] = set()
        self.loop_warnings: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.step_count = 0

        if self.enabled:
            for f in known_failures or []:
                if not isinstance(f, dict) or f.get("failure_kind") != "locked":
                    continue
                act = str(f.get("action_type") or "Open")
                tgt = str(f.get("target_id") or "")
                k = _guard_target_key(tgt)
                if k:
                    self.receptacle_states[k] = "locked"
                    self.receptacle_display[k] = tgt
                    self.failed_pairs[(act, k)] = {
                        "action_type": act,
                        "target": tgt,
                        "reason": "locked in history",
                        "hard": True,
                        "source": "history",
                    }
                    self.hard_blocked_pairs.add((act, k))

            for st in seed_history_states or []:
                if not isinstance(st, dict):
                    continue
                if str(st.get("state") or "").lower() == "locked":
                    tgt = str(st.get("receptacle_id") or st.get("object_key") or "")
                    k = _guard_target_key(tgt)
                    if k:
                        self.receptacle_states[k] = "locked"
                        self.receptacle_display[k] = tgt
                        self.hard_blocked_pairs.add(("Open", k))

    def _log_event(self, kind: str, detail: str, target: str = "") -> dict[str, Any]:
        ev = {"step": self.step_count, "kind": kind, "target": target, "detail": detail}
        self.events.append(ev)
        return ev

    def record_step(
        self,
        action_dict: dict[str, Any] | None,
        action_description: str,
        success: Any,
        env_feedback: str,
    ) -> list[dict[str, Any]]:
        """Update guard state strictly from observable action + env feedback."""
        if not self.enabled:
            return []
        self.step_count += 1
        step_events: list[dict[str, Any]] = []
        act, keys, display = _extract_action_keys(action_dict)
        fb = str(env_feedback or "")
        fb_l = fb.lower()
        primary_key = keys[0] if keys else ""

        def _mark_failed(pair_act: str, reason: str, *, hard: bool = True) -> None:
            for k in keys:
                self.failed_pairs[(pair_act, k)] = {
                    "action_type": pair_act,
                    "target": display or k,
                    "reason": reason,
                    "hard": hard,
                    "source": "probe",
                }
                if hard:
                    self.hard_blocked_pairs.add((pair_act, k))

        if "critical memory-dependent error" in fb_l:
            for k in keys:
                self.critical_error_targets.add(k)
                self.receptacle_display.setdefault(k, display or k)
            if act and act != "PickUp":
                _mark_failed(act, "critical memory-dependent error", hard=True)
            step_events.append(
                self._log_event("critical_memory_error", f"{act} {display}", display)
            )

        is_locked = bool(_LOCKED_RE.search(fb_l))
        if is_locked:
            for k in keys:
                self.receptacle_states[k] = "locked"
                self.receptacle_display[k] = display or k
            _mark_failed("Open", "locked", hard=True)
            step_events.append(self._log_event("locked", f"Open {display} is locked", display))

        def _mark_put_failed(reason: str, *, hard: bool = True) -> None:
            held_type = normalize_type(self.holding_object)
            if held_type:
                hk = _alpha_lower(held_type)
                for k in keys:
                    self.failed_put_by_held[(hk, k)] = {
                        "action_type": act or "PutObject",
                        "held_type": held_type,
                        "target": display or k,
                        "reason": reason,
                        "hard": hard,
                        "source": "probe",
                    }
            else:
                _mark_failed(act or "PutObject", reason, hard=hard)

        if "not a valid object type" in fb_l:
            _mark_put_failed("invalid object type for receptacle", hard=True)
            step_events.append(
                self._log_event("failed_put_invalid_type", f"{act} {display}", display)
            )
        elif "no valid positions" in fb_l:
            _mark_put_failed("no valid positions", hard=True)
            step_events.append(
                self._log_event("failed_put_no_position", f"{act} {display}", display)
            )
        elif "navigate to it first" in fb_l:
            for k in keys:
                self.needs_nav_pairs.add((act, k))
            step_events.append(
                self._log_event("failed_toggle_needs_nav", f"{act} {display}", display)
            )
        elif (success is False or fb_l.startswith(("action failed", "failed to"))) and (
            act and keys and not is_locked
        ):
            _mark_failed(act, format_step_feedback(fb, success), hard=False)
            step_events.append(self._log_event("failed_action", f"{act} {display}", display))

        # Observable interaction-state transitions.
        if act == "Open" and success is True and not is_locked:
            for k in keys:
                self.receptacle_states[k] = "open"
                self.receptacle_display[k] = display or k
            step_events.append(self._log_event("opened", f"{display} is now OPEN", display))
        elif act == "Close" and success is True:
            for k in keys:
                self.receptacle_states[k] = "closed"
                self.receptacle_display[k] = display or k
            step_events.append(self._log_event("closed", f"{display} is now CLOSED", display))
        elif act == "ToggleOn" and success is True:
            for k in keys:
                self.receptacle_states[k] = "on"
                self.receptacle_display[k] = display or k
            step_events.append(self._log_event("toggled_on", f"{display} is now ON", display))
        elif act == "ToggleOff" and success is True:
            for k in keys:
                self.receptacle_states[k] = "off"
                self.receptacle_display[k] = display or k
            step_events.append(self._log_event("toggled_off", f"{display} is now OFF", display))
        elif act == "PickUp" and success is True:
            m = re.search(r"picked up\s+([^\s.,]+)", fb, re.IGNORECASE)
            self.holding_object = display or (m.group(1) if m else "object")
            step_events.append(
                self._log_event("picked_up", f"holding {self.holding_object}", display)
            )
        elif act == "PutObject" and success is True and "put object" in fb_l:
            self.holding_object = None
            step_events.append(self._log_event("put_down", f"put on/in {display}", display))
        elif act == "Navigate" and success is True:
            if primary_key and primary_key in keys and self.current_nav_target in keys:
                msg = f"Repeated Navigate to {display} (already here)"
                self.loop_warnings.append(msg)
                step_events.append(self._log_event("repeat_1step", msg, display))
            if primary_key:
                self.current_nav_target = primary_key
                self.current_nav_display = display or primary_key
                self.receptacle_display.setdefault(primary_key, display or primary_key)
            # Soft failures (not visible / not in reach) are stale once we reach the target.
            self.failed_pairs = {
                (pa, pk): v
                for (pa, pk), v in self.failed_pairs.items()
                if pk not in keys or v.get("hard", True)
            }
            # Clear temporary needs_nav flags for this target once we navigated to it.
            self.needs_nav_pairs = {
                (pa, pk) for (pa, pk) in self.needs_nav_pairs if pk not in set(keys)
            }
            step_events.append(self._log_event("navigated", f"at {display}", display))
        elif act == "MoveForward" and success is True:
            self.current_nav_target = None
            self.current_nav_display = None
        elif act == "Done" and "stopped before task completion" in fb_l:
            msg = "Premature Done stopped before task completion"
            self.loop_warnings.append(msg)
            step_events.append(self._log_event("premature_done", msg, ""))

        # A successful world-state change is progress: earlier loop blocks no longer apply.
        if success is True and act in (
            "PickUp",
            "PutObject",
            "Open",
            "Close",
            "ToggleOn",
            "ToggleOff",
        ):
            self.cycle_blocked_pairs.clear()
            if act in ("PickUp", "PutObject"):
                self.recent_actions.clear()

        # Detect 1-step non-productive repeats and 2-cycles.
        sig = (act, primary_key, action_description or f"{act} {display}", success)
        if act not in ("RotateLeft", "RotateRight", "MoveForward", "Done"):
            if self.recent_actions:
                prev_act, prev_key, _, _ = self.recent_actions[-1]
                if (prev_act, prev_key) == (act, primary_key) and primary_key:
                    msg = f"Repeated action {act} {display} twice in a row"
                    if msg not in self.loop_warnings:
                        self.loop_warnings.append(msg)
                    for k in keys:
                        self.cycle_blocked_pairs.add((act, k))
                    step_events.append(self._log_event("repeat_1step", msg, display))
            if len(self.recent_actions) >= 2:
                a2, k2, _, _ = self.recent_actions[-2]
                a1, k1, _, _ = self.recent_actions[-1]
                if (
                    (a2, k2) == (act, primary_key)
                    and (a1, k1) != (act, primary_key)
                    and primary_key
                ):
                    msg = f"2-cycle detected: {a2} {display} <-> {a1} {self.receptacle_display.get(k1, k1)}"
                    if msg not in self.loop_warnings:
                        self.loop_warnings.append(msg)
                    for k in keys:
                        self.cycle_blocked_pairs.add((act, k))
                    step_events.append(self._log_event("cycle_2step", msg, display))
        self.recent_actions.append(sig)
        return step_events

    def _block_reason(
        self, action_dict: dict[str, Any] | None, *, include_soft: bool = True
    ) -> tuple[bool, str, bool]:
        """Return (blocked, reason, is_hard)."""
        act, keys, display = _extract_action_keys(action_dict)
        if not act or act in _TRIVIAL_ACTIONS or not keys:
            return False, "", False

        for k in keys:
            if act == "PutObject" and self.holding_object:
                hk = _alpha_lower(normalize_type(self.holding_object))
                fph = self.failed_put_by_held.get((hk, k))
                if fph is not None:
                    return (
                        True,
                        f"{act} {fph['held_type']} on {display}: {fph['reason']}",
                        bool(fph.get("hard", True)),
                    )
            fp = self.failed_pairs.get((act, k))
            if fp is not None:
                return True, f"{act} {display}: {fp['reason']}", bool(fp.get("hard", True))
            if (act, k) in self.hard_blocked_pairs:
                return True, f"{act} {display}: blocked constraint", True
            st = self.receptacle_states.get(k)
            if act == "Open" and st in ("open", "locked"):
                return True, f"{display} is already {st}", True
            if act == "Close" and st == "closed":
                return True, f"{display} is already closed", False
            if act == "ToggleOn" and st == "on":
                return True, f"{display} is already on", False
            if act == "ToggleOff" and st == "off":
                return True, f"{display} is already off", False
            if (act, k) in self.needs_nav_pairs:
                return True, f"must Navigate to {display} before {act}", False

        if include_soft:
            if act == "Navigate" and self.current_nav_target and self.current_nav_target in keys:
                return True, f"already navigated to {display}", False
            for k in keys:
                if (act, k) in self.cycle_blocked_pairs:
                    return True, f"repeating {act} {display} would continue a loop", False
        return False, "", False

    def is_action_blocked(self, action_dict: dict[str, Any] | None) -> tuple[bool, str]:
        """Check whether an action (including dict-fallback predictions) is blocked."""
        if not self.enabled or not self.action_filter:
            return False, ""
        blocked, reason, _ = self._block_reason(action_dict, include_soft=True)
        return blocked, reason

    def filter_available_actions(
        self,
        available_actions: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        """Filter blocked actions while preserving action_ids and never stranding the agent."""
        if not self.enabled or not self.action_filter:
            return list(available_actions), 0
        actions = list(available_actions or [])
        has_nontrivial = any(
            str(a.get("action_type") or "") not in _TRIVIAL_ACTIONS for a in actions
        )

        filtered = [a for a in actions if not self._block_reason(a, include_soft=True)[0]]
        if has_nontrivial and not any(
            str(a.get("action_type") or "") not in _TRIVIAL_ACTIONS for a in filtered
        ):
            # Safety valve step 1: relax soft loop/already-at rules, keep hard failures/open/locked.
            filtered = [a for a in actions if not self._block_reason(a, include_soft=False)[2]]
        if has_nontrivial and not any(
            str(a.get("action_type") or "") not in _TRIVIAL_ACTIONS for a in filtered
        ):
            # Safety valve step 2: return unfiltered list rather than stranding planner.
            return actions, 0
        return filtered, len(actions) - len(filtered)

    def render_guard_block(self) -> dict[str, Any] | None:
        """Render a sanitizer-safe context block describing active probe guard state."""
        if not self.enabled:
            return None
        lines: list[str] = []
        if self.holding_object:
            lines.append(
                f"- Holding: {self.holding_object}. Do NOT emit Done until the task/placement is complete."
            )
        if self.current_nav_display:
            lines.append(
                f"- Currently at: {self.current_nav_display} (do NOT repeat Navigate here)."
            )

        def _dedup_state(target_state: str) -> list[str]:
            seen_lbl: set[str] = set()
            out_lbl: list[str] = []
            for k, v in self.receptacle_states.items():
                if v != target_state:
                    continue
                lbl = self.receptacle_display.get(k, k)
                if lbl not in seen_lbl:
                    seen_lbl.add(lbl)
                    out_lbl.append(lbl)
            return out_lbl

        open_list = _dedup_state("open")
        closed_list = _dedup_state("closed")
        locked_list = _dedup_state("locked")
        on_list = _dedup_state("on")
        if locked_list:
            lines.append(f"- LOCKED (never try to Open): {', '.join(locked_list[:8])}")
        if open_list:
            lines.append(f"- Already OPEN (do NOT re-open): {', '.join(open_list[:8])}")
        if closed_list:
            lines.append(f"- CLOSED: {', '.join(closed_list[:8])}")
        if on_list:
            lines.append(f"- Already ON: {', '.join(on_list[:6])}")

        seen_fp: set[str] = set()
        fp_items: list[str] = []
        for (act, _k), info in self.failed_pairs.items():
            label = f"{act} {info['target']} ({info['reason']})"
            if label not in seen_fp:
                seen_fp.add(label)
                fp_items.append(label)
        for info in self.failed_put_by_held.values():
            label = (
                f"{info['action_type']} {info['held_type']}->{info['target']} ({info['reason']})"
            )
            if label not in seen_fp:
                seen_fp.add(label)
                fp_items.append(label)
        if fp_items:
            lines.append(f"- Failed / blocked actions (DO NOT REPEAT): {'; '.join(fp_items[:8])}")
        if self.loop_warnings:
            lines.append(f"- Loop warning: {'; '.join(self.loop_warnings[-3:])}")
        if not lines:
            return None
        desc = f"{RETRIEVED_HEADER} Guard / Probe Interaction State:\n" + "\n".join(lines)
        return {
            "session_name": "loci_v2_guard",
            "description": desc,
            "total_steps": self.step_count,
            "steps": [],
        }

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable summary of guard state and events."""
        return {
            "enabled": self.enabled,
            "action_filter": self.action_filter,
            "steps_recorded": self.step_count,
            "holding_object": self.holding_object,
            "current_nav_target": self.current_nav_display,
            "receptacle_states": {
                self.receptacle_display.get(k, k): v for k, v in self.receptacle_states.items()
            },
            "failed_pairs": [
                {
                    "action_type": v["action_type"],
                    "target": v["target"],
                    "reason": v["reason"],
                    "hard": bool(v.get("hard")),
                }
                for v in self.failed_pairs.values()
            ]
            + [
                {
                    "action_type": v["action_type"],
                    "held_type": v["held_type"],
                    "target": v["target"],
                    "reason": v["reason"],
                    "hard": bool(v.get("hard")),
                }
                for v in self.failed_put_by_held.values()
            ],
            "critical_error_targets": sorted(
                self.receptacle_display.get(k, k) for k in self.critical_error_targets
            ),
            "loop_warnings": list(self.loop_warnings),
            "n_events": len(self.events),
            "events": list(self.events),
        }
