"""Memory write phase v2: structured canonical VLM notes + SigLIP2 embeddings.

Uses only observation-time history fields from ``common.observation_steps`` and
``probe['instruction']``. GPU/network/image packages are imported lazily so
prompt builders and note parsers can be imported and tested completely offline.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

DEFAULT_OUT_DIR = Path("prep_v2")
DEFAULT_DATA_ROOT = Path("emem_root")
V1_PREP_DIRNAME = "prep"
DEFAULT_EMBED_MODEL = "google/siglip2-so400m-patch14-384"
DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
ROOMS = ("LivingRoom", "Bathroom", "Kitchen", "Bedroom")
MAX_FACTS = 12
MAX_NOTE_CHARS = 360

MEMORY_WRITE_SYSTEM_PROMPT = (
    "You are the memory writer of a household robot. Inspect this egocentric RGB frame "
    "and list small movable objects and their supporting furniture or containers, plus "
    "any clearly visible container/appliance state (open, closed, locked, on, off, held).\n"
    "Rules:\n"
    "1. Use canonical UNCOLORED CamelCase English names (no color or condition prefixes "
    "like BluePen, RedApple, CleanedEgg). Distinguish receptacles accurately: DiningTable, "
    "CoffeeTable, SideTable, Desk, CounterTop, Shelf, Drawer, Cabinet, Dresser, TVStand, "
    "ShelvingUnit, SinkBasin, BathtubBasin, Fridge, Microwave, Safe, Bed, Sofa, ArmChair, "
    "Toilet, GarbageCan, StoveBurner.\n"
    "2. Check foreground, mid-ground, and peripheral surfaces carefully so small items "
    "are not missed.\n"
    "3. Output zero filler: never list walls, floors, ceilings, windows, shadows, lighting, "
    "or empty-room remarks.\n"
    "4. Output zero duplicates and never invent or repeat objects not clearly visible.\n"
    "5. Respond ONLY with compact JSON: "
    '{"facts":[{"object":"ObjectName","rel":"on|in|inside","receptacle":"ReceptacleName",'
    '"state":"optional"}]}. '
    'Use "facts":[] if no movable object or container state is clearly visible. Max 12 facts.'
)

_ALLOWED_METADATA_KEYS = (
    "room",
    "scene",
    "action_type",
    "target",
    "nl",
    "success",
    "message",
)

_FILLER_TOKENS = frozenset(
    {
        "wall",
        "walls",
        "floor",
        "floors",
        "ceiling",
        "ceilings",
        "window",
        "windows",
        "doorway",
        "doorframe",
        "shadow",
        "shadows",
        "light",
        "lighting",
        "background",
        "surface",
        "surfaces",
        "furniture",
        "object",
        "objects",
        "item",
        "items",
        "thing",
        "things",
        "none",
        "nothing",
        "na",
        "n/a",
        "empty",
        "unknown",
        "room",
        "area",
        "view",
        "image",
        "frame",
        "scene",
    }
)

_EMPTY_LINE_RE = re.compile(
    r"\b(?:no\s+(?:small|movable|other|visible|relevant|additional)?\s*objects?|"
    r"nothing\s+(?:is\s+)?(?:visible|found|seen|here|else)|"
    r"empty\s+(?:room|view|frame|surface)|"
    r"none\s+(?:visible|seen|detected)|"
    r"not\s+visible|cannot\s+see)\b",
    re.I,
)

_SYNONYMS = {
    "draw": "Drawer",
    "draws": "Drawer",
    "drawer": "Drawer",
    "drawers": "Drawer",
    "counter": "CounterTop",
    "counters": "CounterTop",
    "countertop": "CounterTop",
    "kitchencounter": "CounterTop",
    "nightstand": "SideTable",
    "endtable": "SideTable",
    "sidetable": "SideTable",
    "bedsidetable": "SideTable",
    "diningtable": "DiningTable",
    "coffeetable": "CoffeeTable",
    "tvstand": "TVStand",
    "tvtable": "TVStand",
    "shelving": "Shelf",
    "shelvingunit": "ShelvingUnit",
    "bookshelf": "Shelf",
    "bookcase": "Shelf",
    "shelf": "Shelf",
    "shelves": "Shelf",
    "cupboard": "Cabinet",
    "cabinet": "Cabinet",
    "cabinets": "Cabinet",
    "refrigerator": "Fridge",
    "fridge": "Fridge",
    "microwave": "Microwave",
    "oven": "Oven",
    "trash": "GarbageCan",
    "trashcan": "GarbageCan",
    "trashbin": "GarbageCan",
    "bin": "GarbageCan",
    "wastebasket": "GarbageCan",
    "garbagecan": "GarbageCan",
    "couch": "Sofa",
    "sofa": "Sofa",
    "armchair": "ArmChair",
    "chair": "Chair",
    "basin": "SinkBasin",
    "sinkbasin": "SinkBasin",
    "bathtubbasin": "BathtubBasin",
    "sink": "Sink",
    "stove": "StoveBurner",
    "stoveburner": "StoveBurner",
    "burner": "StoveBurner",
    "dresser": "Dresser",
    "desk": "Desk",
    "bed": "Bed",
    "safe": "Safe",
    "toilet": "Toilet",
    "cellphone": "CellPhone",
    "phone": "CellPhone",
    "smartphone": "CellPhone",
    "creditcard": "CreditCard",
    "remotecontrol": "RemoteControl",
    "remote": "RemoteControl",
    "alarmclock": "AlarmClock",
    "spraybottle": "SprayBottle",
    "dishsponge": "DishSponge",
    "saltshaker": "SaltShaker",
    "peppershaker": "PepperShaker",
    "butterknife": "ButterKnife",
    "winebottle": "WineBottle",
    "waterbottle": "WaterBottle",
    "wateringcan": "WateringCan",
    "toiletpaper": "ToiletPaper",
    "soapbar": "SoapBar",
    "soapbottle": "SoapBottle",
    "handtowel": "HandTowel",
    "tissuebox": "TissueBox",
    "baseballbat": "BaseballBat",
    "tennisracket": "TennisRacket",
    "floorlamp": "FloorLamp",
    "desklamp": "DeskLamp",
    "houseplant": "HousePlant",
    "keychain": "KeyChain",
    "newspaper": "Newspaper",
    "watch": "Watch",
    "laptop": "Laptop",
    "book": "Book",
    "bowl": "Bowl",
    "plate": "Plate",
    "mug": "Mug",
    "cup": "Cup",
    "pen": "Pen",
    "pencil": "Pencil",
    "candle": "Candle",
    "pot": "Pot",
    "pan": "Pan",
    "kettle": "Kettle",
    "apple": "Apple",
    "egg": "Egg",
    "bread": "Bread",
    "knife": "Knife",
    "fork": "Fork",
    "spoon": "Spoon",
    "pillow": "Pillow",
    "box": "Box",
    "bottle": "Bottle",
    "vase": "Vase",
    "statue": "Statue",
    "teapot": "Kettle",
}

_MODIFIER_PREFIX_RE = re.compile(
    r"^(Blue|Green|Red|Yellow|White|Black|Brown|Gray|Grey|Pink|Purple|Orange|"
    r"Silver|Gold|Dark|Light|Small|Large|Big|Tiny|Cleaned|Clean|Dirty|Used|"
    r"Broken|Wet|Dry|Open|Opened|Closed|Locked)(?=[A-Z][a-z])"
)
_MODIFIER_PROTECTED = frozenset(
    {
        ("White", "Board"),
        ("Black", "Board"),
        ("Light", "Switch"),
        ("Dark", "Chocolate"),
        ("Open", "Space"),
    }
)
_MODIFIER_STATE_MAP = {
    "Open": "open",
    "Opened": "open",
    "Closed": "closed",
    "Locked": "locked",
    "Dirty": "dirty",
    "Cleaned": "clean",
    "Clean": "clean",
    "Broken": "broken",
}

_REL_MAP = {
    "on": "on",
    "onto": "on",
    "atop": "on",
    "on top of": "on",
    "resting on": "on",
    "sitting on": "on",
    "in": "in",
    "into": "in",
    "within": "in",
    "inside": "inside",
    "inside of": "inside",
}

_VALID_STATES = {
    "open": "open",
    "opened": "open",
    "closed": "closed",
    "shut": "closed",
    "locked": "locked",
    "unlocked": "unlocked",
    "on": "on",
    "toggled_on": "on",
    "toggled on": "on",
    "off": "off",
    "toggled_off": "off",
    "toggled off": "off",
    "held": "held",
    "holding": "held",
    "picked_up": "held",
    "dirty": "dirty",
    "clean": "clean",
    "broken": "broken",
}

_LINE_FACT_RE = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?"
    r"(?P<obj>[A-Za-z][A-Za-z0-9_ ]{0,40}?)\s+"
    r"(?P<rel>on\s+top\s+of|inside\s+of|resting\s+on|sitting\s+on|on|in|inside|within|atop)\s+"
    r"(?:the\s+|a\s+|an\s+)?"
    r"(?P<rec>[A-Za-z][A-Za-z0-9_ ]{0,40}?)"
    r"(?:\s*\((?P<state>[^)]{1,30})\)|\s*\[(?P<state2>[^\]]{1,30})\])?\s*$",
    re.I,
)

_STATE_ONLY_RE = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[.)]\s*)?"
    r"(?P<obj>[A-Za-z][A-Za-z0-9_ ]{0,40}?)\s+"
    r"(?:is\s+|:\s*)"
    r"(?P<state>opened|open|closed|locked|unlocked|toggled\s+on|toggled\s+off|on|off|held)\s*$",
    re.I,
)

_COORD_SUFFIX_RE = re.compile(r"\|.*$")


def _clean_target_label(target: Any) -> str:
    if not isinstance(target, str) or not target.strip():
        return ""
    raw = target.strip()
    if raw.endswith(("|SinkBasin", "|BathtubBasin")):
        return raw.rsplit("|", 1)[-1]
    return _COORD_SUFFIX_RE.sub("", raw).strip()


def _to_camel(raw: str) -> str:
    text = re.sub(r"^(?:the|a|an)\s+", "", raw.strip(), flags=re.I)
    text = re.sub(r"[^A-Za-z0-9_ ]+", " ", text).strip()
    if not text:
        return ""
    key = re.sub(r"[\s_]+", "", text).lower()
    if key in _SYNONYMS:
        return _SYNONYMS[key]
    parts = [p for p in re.split(r"[\s_]+", text) if p]
    if len(parts) > 1:
        # Strip leading standalone color/condition adjectives like "blue pen".
        while len(parts) > 1 and parts[0].capitalize() in {
            "Blue",
            "Green",
            "Red",
            "Yellow",
            "White",
            "Black",
            "Brown",
            "Gray",
            "Grey",
            "Pink",
            "Purple",
            "Orange",
            "Silver",
            "Gold",
            "Small",
            "Large",
            "Big",
            "Tiny",
            "Cleaned",
            "Dirty",
            "Broken",
            "Open",
            "Opened",
            "Closed",
            "Locked",
        }:
            if (parts[0].capitalize(), parts[1].capitalize()) in _MODIFIER_PROTECTED:
                break
            parts.pop(0)
        joined_key = "".join(parts).lower()
        if joined_key in _SYNONYMS:
            return _SYNONYMS[joined_key]
        return "".join(p[0].upper() + p[1:] for p in parts)
    tok = parts[0]
    if tok.islower():
        return tok[0].upper() + tok[1:]
    return tok


def _canonical_entity(raw: Any) -> tuple[str, str]:
    """Return ``(canonical_name, inferred_state)``; empty name means filler."""
    if not isinstance(raw, str):
        return "", ""
    text = raw.strip().strip("`'\".,;:!?")
    if not text or _EMPTY_LINE_RE.search(text):
        return "", ""
    # Strip trailing instance coordinates if present.
    text = _clean_target_label(text)
    inferred_state = ""
    raw_words = [p for p in re.split(r"[\s_]+", text) if p]
    if len(raw_words) > 1 and raw_words[0].capitalize() in _MODIFIER_STATE_MAP:
        inferred_state = _MODIFIER_STATE_MAP[raw_words[0].capitalize()]
    name = _to_camel(text)
    if not name:
        return "", ""
    match = _MODIFIER_PREFIX_RE.match(name)
    if match:
        prefix = match.group(1)
        rest = name[len(prefix) :]
        if (prefix, rest) not in _MODIFIER_PROTECTED and len(rest) >= 2:
            if not inferred_state and prefix in _MODIFIER_STATE_MAP:
                inferred_state = _MODIFIER_STATE_MAP[prefix]
            name = _SYNONYMS.get(rest.lower(), rest)
    # Remove trailing plural 's' only if the singular is a known synonym.
    if name.lower() in _FILLER_TOKENS:
        return "", ""
    canon = _SYNONYMS.get(name.lower(), name)
    if canon.lower() in _FILLER_TOKENS:
        return "", ""
    if not re.match(r"^[A-Za-z][A-Za-z0-9]*$", canon):
        return "", ""
    return canon, inferred_state


def _normalize_rel(raw: Any) -> str:
    if not isinstance(raw, str):
        return "on"
    key = re.sub(r"\s+", " ", raw.strip().lower())
    return _REL_MAP.get(key, "on" if key in {"", "at", "near"} else "in" if "in" in key else "on")


def _normalize_state(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    key = re.sub(r"[^a-z_ ]+", "", raw.strip().lower()).strip()
    return _VALID_STATES.get(key, "")


def _extract_json_payload(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _build_fact(
    obj_raw: Any, rel_raw: Any, rec_raw: Any, state_raw: Any = ""
) -> dict[str, str] | None:
    obj, obj_state = _canonical_entity(obj_raw)
    if not obj:
        return None
    rec, rec_state = _canonical_entity(rec_raw) if rec_raw else ("", "")
    state = _normalize_state(state_raw) or rec_state or obj_state
    if not rec:
        if not state:
            return None
        fact: dict[str, str] = {"object": obj, "rel": "", "receptacle": "", "state": state}
        return fact
    rel = _normalize_rel(rel_raw)
    fact = {"object": obj, "rel": rel, "receptacle": rec}
    if state:
        fact["state"] = state
    return fact


def _dedupe_facts(facts: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    index_by_key: dict[tuple[str, str, str], int] = {}
    for f in facts:
        key = (f["object"].lower(), f["rel"], f["receptacle"].lower())
        if key in index_by_key:
            idx = index_by_key[key]
            # Prefer version that carries an explicit visible state.
            if f.get("state") and not out[idx].get("state"):
                out[idx] = f
            continue
        index_by_key[key] = len(out)
        out.append(f)
        if len(out) >= MAX_FACTS:
            break
    return out


def _format_facts(facts: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for f in facts:
        if f["receptacle"]:
            item = f"{f['object']} {f['rel']} {f['receptacle']}"
        else:
            item = f"{f['object']}"
        if f.get("state"):
            item += f" ({f['state']})"
        parts.append(item)
    text = "; ".join(parts)
    if len(text) <= MAX_NOTE_CHARS:
        return text
    kept: list[str] = []
    total = 0
    for p in parts:
        extra = len(p) + (2 if kept else 0)
        if total + extra > MAX_NOTE_CHARS:
            break
        kept.append(p)
        total += extra
    return "; ".join(kept)


def build_note_messages(step: dict, image_data_url: str) -> list[dict]:
    """Build VLM note-writer chat messages using only allowed observation metadata."""
    safe = {k: step.get(k) for k in _ALLOWED_METADATA_KEYS}
    meta_parts: list[str] = []
    if safe.get("room"):
        meta_parts.append(f"room={safe['room']}")
    if safe.get("action_type"):
        tgt = _clean_target_label(safe.get("target"))
        act = f"{safe['action_type']} {tgt}".strip()
        meta_parts.append(f"action={act}")
    if safe.get("nl"):
        nl = re.sub(r"\s+", " ", str(safe["nl"])).strip()[:160]
        if nl:
            meta_parts.append(f"step_desc={nl}")
    if safe.get("success") is False:
        msg = re.sub(r"\s+", " ", str(safe.get("message") or "")).strip()[:160]
        meta_parts.append(f"outcome=FAILED {msg}".strip())
    elif safe.get("message"):
        msg = re.sub(r"\s+", " ", str(safe["message"])).strip()[:120]
        if any(
            tok in msg.lower() for tok in ("lock", "fail", "error", "violation", "intervention")
        ):
            meta_parts.append(f"feedback={msg}")
    user_text = "Write the compact JSON memory facts for this frame."
    if meta_parts:
        user_text += "\nEgocentric step context: " + " | ".join(meta_parts)
    return [
        {"role": "system", "content": MEMORY_WRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        },
    ]


def parse_note_response(raw_text: str) -> tuple[str, list[dict]]:
    """Parse JSON or line-formatted VLM memory-writer output into ``(clean_note, note_facts)``."""
    text = (raw_text or "").strip()
    if not text:
        return "", []
    facts: list[dict[str, str]] = []
    parsed = _extract_json_payload(text)
    if parsed is not None:
        items = None
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            for key in ("facts", "objects", "items"):
                if isinstance(parsed.get(key), list):
                    items = parsed[key]
                    break
        if items is not None:
            for item in items:
                if isinstance(item, dict):
                    f = _build_fact(
                        item.get("object") or item.get("obj") or item.get("name"),
                        item.get("rel") or item.get("relation") or "on",
                        item.get("receptacle") or item.get("surface") or item.get("location") or "",
                        item.get("state") or "",
                    )
                    if f is not None:
                        facts.append(f)
                elif isinstance(item, str):
                    _, sub = parse_note_response(item)
                    facts.extend(sub)
            deduped = _dedupe_facts(facts)
            return _format_facts(deduped), deduped

    # Fallback line / semicolon parser.
    cleaned = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.I | re.S)
    segments = re.split(r"[;\n]+", cleaned)
    for seg in segments:
        seg = seg.strip().strip(".")
        if not seg or _EMPTY_LINE_RE.search(seg):
            continue
        m = _LINE_FACT_RE.match(seg)
        if m:
            f = _build_fact(
                m.group("obj"),
                m.group("rel"),
                m.group("rec"),
                m.group("state") or m.group("state2") or "",
            )
            if f is not None:
                facts.append(f)
            continue
        sm = _STATE_ONLY_RE.match(seg)
        if sm:
            f = _build_fact(sm.group("obj"), "", "", sm.group("state"))
            if f is not None:
                facts.append(f)
    deduped = _dedupe_facts(facts)
    return _format_facts(deduped), deduped


def build_query_text(instruction: str) -> str:
    """Build SigLIP2 retrieval query from instruction text only (matches v1 convention)."""
    text = instruction or ""
    objs = [w for w in re.findall(r"\b(?:the|this|a|an) ([A-Z][A-Za-z]+)", text) if w not in ROOMS]
    return f"a photo of a {objs[0]}" if objs else text


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    import numpy as np

    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


async def _write_note(
    client: Any, model: str, step: dict, sem: Any, max_tokens: int
) -> tuple[str, list[dict], int, int, float]:
    async with sem:
        raw_bytes = Path(step["image"]).read_bytes()
        url = "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")
        messages = build_note_messages(step, url)
        t0 = time.time()
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=max_tokens,
            messages=messages,
        )
        raw = (resp.choices[0].message.content or "").strip()
        clean_note, note_facts = parse_note_response(raw)
        usage = getattr(resp, "usage", None)
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        return clean_note, note_facts, pt, ct, time.time() - t0


async def _run_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    if out_dir.resolve().name == V1_PREP_DIRNAME:
        raise ValueError(
            "Refusing to overwrite a v1 prep directory named 'prep'; "
            "use prep_v2 or another output directory"
        )

    import asyncio

    import numpy as np
    import torch
    from openai import AsyncOpenAI
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    from examples.embodied_memory_bench.loci_eval import common

    data_root = Path(args.data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    common.ROOT = data_root

    rows = common.load_rows(args.episodes)[args.shard :: args.n_shards]
    client = AsyncOpenAI(base_url=args.api_base, api_key="EMPTY", timeout=args.timeout)
    proc = AutoProcessor.from_pretrained(args.embed_model)
    enc = AutoModel.from_pretrained(args.embed_model, torch_dtype=torch.float16).cuda().eval()

    def _feats(x: Any) -> Any:
        return x if isinstance(x, torch.Tensor) else x.pooler_output

    sem = asyncio.Semaphore(args.concurrency)
    gate = asyncio.Semaphore(args.episode_concurrency)
    done_n = [0]
    t_start = time.time()

    async def _one(row: dict) -> None:
        async with gate:
            out_json = out_dir / (row["id"] + ".json")
            out_npz = out_dir / (row["id"] + ".npz")
            if out_json.exists() and out_npz.exists():
                done_n[0] += 1
                return
            steps, probe = common.observation_steps(row)
            instruction = probe["instruction"]
            embs = []
            with torch.no_grad():
                for k in range(0, len(steps), 64):
                    ims = [Image.open(s["image"]).convert("RGB") for s in steps[k : k + 64]]
                    px = proc(images=ims, return_tensors="pt").pixel_values.cuda().half()
                    vec = torch.nn.functional.normalize(
                        _feats(enc.get_image_features(pixel_values=px)).float(), dim=-1
                    )
                    embs.append(vec.cpu().numpy())
                query_text = build_query_text(instruction)
                tok = proc(
                    text=[query_text.lower()],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to("cuda")
                q = (
                    torch.nn.functional.normalize(
                        _feats(enc.get_text_features(input_ids=tok.input_ids)).float(), dim=-1
                    )
                    .cpu()
                    .numpy()[0]
                )
            t1 = time.time()
            notes = await asyncio.gather(
                *[_write_note(client, args.model, s, sem, args.max_tokens) for s in steps]
            )
            for s, (clean_note, note_facts, _, _, _) in zip(steps, notes, strict=True):
                s["note"] = clean_note
                s["note_facts"] = note_facts
            ingest = {
                "vlm_calls": len(steps),
                "prompt_tokens": sum(n[2] for n in notes),
                "completion_tokens": sum(n[3] for n in notes),
                "note_wall_s": time.time() - t1,
                "facts_extracted": sum(len(n[1]) for n in notes),
                "empty_notes": sum(1 for n in notes if not n[0]),
            }
            _atomic_savez(out_npz, img=np.concatenate(embs), q=q)
            payload = {
                "prep_version": 2,
                "steps": steps,
                "instruction": instruction,
                "query_text": query_text,
                "ingest": ingest,
            }
            _atomic_write_text(out_json, json.dumps(payload, ensure_ascii=False))
            done_n[0] += 1
            print(
                done_n[0],
                len(rows),
                len(steps),
                ingest["facts_extracted"],
                round(time.time() - t_start, 1),
                flush=True,
            )

    await asyncio.gather(*[_one(r) for r in rows])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Prepare v2 structured VLM notes + SigLIP2 embeddings."
    )
    ap.add_argument("--episodes", required=True, help="Manifest JSONL path")
    ap.add_argument(
        "--out", default=str(DEFAULT_OUT_DIR), help="Output directory (default: prep_v2)"
    )
    ap.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="Dataset root directory (default: emem_root)",
    )
    ap.add_argument(
        "--api-base", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL"
    )
    ap.add_argument("--model", default=DEFAULT_VLM_MODEL, help="VLM model name")
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="SigLIP2 model name")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--episode-concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args(argv)
    import asyncio

    asyncio.run(_run_async(args))


if __name__ == "__main__":
    main()
