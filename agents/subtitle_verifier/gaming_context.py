"""Gaming Terms Context Engine: game-pack detection, OCR glossary harvesting, Whisper prompt building, and phonetic term repair."""

from __future__ import annotations

import difflib
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from schemas.phase4 import VisualIntelligenceManifest


class GameContextProfile(BaseModel):
    """Resolved game/topic context and domain vocabulary used by Whisper and SubtitleVerifierAgent."""

    pack_id: str = "generic_gaming"
    game_title: str = "Gaming Commentary"
    prompt_terms: list[str] = Field(default_factory=list)
    glossary_terms: list[str] = Field(default_factory=list)
    ocr_terms: list[str] = Field(default_factory=list)
    ocr_timed_terms: list[tuple[float, str]] = Field(default_factory=list)
    active_packs: list[str] = Field(default_factory=list)


# Universal gaming vocabulary always active
_UNIVERSAL_GAMING_TERMS: list[str] = [
    "boss", "miniboss", "HP", "FP", "MP", "XP", "DPS", "AoE", "NPC", "PvP", "PvE",
    "aggro", "crit", "buff", "debuff", "cooldown", "ult", "ultimate", "parry", "dodge",
    "roll", "i-frames", "hitbox", "stagger", "poise", "stamina", "flask", "heal", "revive",
    "respawn", "spawn", "loot", "drop", "farm", "phase 2", "one-shot", "clutch", "no-hit",
    "kite", "tank", "mage", "melee", "TPing", "ping", "lag", "FPS", "1080p", "1440p",
    "GG", "AFK", "HUD", "inventory", "loadout", "build", "talisman", "relic", "skill",
    "status effect", "bleed", "frost", "poison", "rot", "burn", "stun", "grabbed",
    "attack power", "lightning attack power", "holy attack power", "magic attack power",
    "fire attack power", "damage negation", "staff", "sword", "shield", "bow", "greatbow",
]

# Domain-specific game packs (pack_id -> title, trigger_keywords, canonical_terms)
_GAME_PACKS: dict[str, dict[str, object]] = {
    "nightreign_souls": {
        "title": "Elden Ring Nightreign",
        "triggers": [
            "tricephalos", "nightreign", "nightlord", "limveld", "commence expedition",
            "glintstone", "recluse", "wylder", "magma wyrm", "black knife", "elden ring",
            "site of grace", "nightfarer", "evergaol", "smithing stone", "rain of arrows",
            "improved damage negation", "flask of crimson", "sorcery", "incantation",
        ],
        "terms": [
            "Nightreign", "Tricephalos", "Gladius", "Nightlord", "Limveld", "Nightfarer",
            "Commence expedition", "Recluse", "Wylder", "Guardian", "Duchess", "Ironeye",
            "Raider", "Executor", "Revenant", "Magma Wyrm", "Black Knife", "Black Knife Assassin",
            "Tree Sentinel", "Bell Bearing Hunter", "Margit", "Fell Omen", "Demi-Human Queen",
            "Crucible Knight", "Draconic Tree Sentinel", "Glintstone", "Glintstone Staff",
            "Glintstone Shard", "Great Glintstone Shard", "Glintstone Pebble", "Comet Azur",
            "Lightning Attack Power", "Holy Attack Power", "Magic Attack Power", "Fire Attack Power",
            "Damage Negation", "Improved Damage Negation", "Attack Power of Skills",
            "Site of Grace", "Grace", "Runes", "Flask", "Talisman", "Relic", "Sorcery",
            "Incantation", "Seal", "Greatbow", "Rain of Arrows", "Ash of War", "Weapon Art",
            "Spirit Spring", "Evergaol", "Smithing Stone", "Night's Tide", "Day 1", "Day 2",
        ],
    },
    "dark_souls": {
        "title": "Dark Souls",
        "triggers": [
            "dark souls", "ds1", "ds2", "ds3", "demon of song", "demon_of_song",
            "shrine of amana", "majula", "drangleic", "estus", "bonfire", "hollow",
            "fume knight", "sir alonne", "smelter demon", "looking glass knight",
            "pursuer", "velstadt", "nashandra", "ornstein", "smough", "artorias",
            "soul level", "human effigy", "lifegem", "fog gate",
        ],
        "terms": [
            "Dark Souls", "Dark Souls 2", "DS2", "Demon of Song", "Shrine of Amana",
            "Majula", "Drangleic", "Estus", "Estus Flask", "Bonfire", "Hollow",
            "Human Effigy", "Lifegem", "Fog Gate", "Souls", "Dex", "Faith", "Strength",
            "Intelligence", "Aggro", "Hitbox", "i-frames", "Grab", "Poison", "Melee",
            "Staff", "Ring", "TPed", "Fume Knight", "Smelter Demon", "Pursuer",
        ],
    },
    "silksong_hollow_knight": {
        "title": "Hollow Knight: Silksong",
        "triggers": ["silksong", "hollow knight", "hornet", "pharloom", "geo", "nail", "charm", "radiance"],
        "terms": [
            "Silksong", "Hornet", "Pharloom", "Hollow Knight", "Radiance", "Soul", "Silk",
            "Nail", "Needle", "Charm", "Bench", "Mask", "Geo", "Pogo", "Dash", "Parry", "No-Hit",
        ],
    },
    "tactical_fps": {
        "title": "Tactical FPS",
        "triggers": ["valorant", "csgo", "cs2", "spike", "bombsite", "eco round", "headshot", "ace", "clutch"],
        "terms": [
            "Valorant", "CS2", "Spike", "Plant", "Defuse", "Headshot", "Wallbang", "Flick",
            "Clutch", "Ace", "Eco", "Force Buy", "Flash", "Smoke", "Molly", "Peek", "Jiggle Peek",
            "One-Tap", "Operator", "Vandal", "Phantom", "AWP", "AK-47", "Site A", "Site B",
        ],
    },
}

# Universal high-precision gaming ASR repairs: (regex, replacement, repair_tag)
_UNIVERSAL_REPAIRS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\blaitni\w*\s+a+tak\s+pavar\b", re.I), "lightning attack power", "gaming:lightning_attack_power"),
    (re.compile(r"\b(?:holy|loli|holi)\s+a+tak\s+pavar\b", re.I), "holy attack power", "gaming:holy_attack_power"),
    (re.compile(r"\ba+tak\s+pavar\b", re.I), "attack power", "gaming:attack_power"),
    (re.compile(r"\b(?:tee-?ping|steeping)\b", re.I), "TPing", "gaming:TPing"),
    (re.compile(r"\b(\d+)\s*-\s*(\d+)\s*gb\b", re.I), r"\1-\2 GB", "gaming:GB"),
    (re.compile(r"\b(\d+)\s*gb\b", re.I), r"\1 GB", "gaming:GB"),
    (re.compile(r"\b1080\s*p\b", re.I), "1080p", "gaming:1080p"),
    (re.compile(r"\b1440\s*p\b", re.I), "1440p", "gaming:1440p"),
    (re.compile(r"\b(\d+)\s*fps\b", re.I), r"\1 FPS", "gaming:FPS"),
    (re.compile(r"\bone[\s-]+dead\b", re.I), "one-shot", "gaming:one-shot"),
    (re.compile(r"\bone\s+short\b", re.I), "one-shot", "gaming:one-shot"),
    (re.compile(r"\bno\s+heat\b", re.I), "no-hit", "gaming:no-hit"),
    (re.compile(r"\bh\.?\s*p\.?\b", re.I), "HP", "gaming:HP"),
    (re.compile(r"\bf\.?\s*p\.?\b", re.I), "FP", "gaming:FP"),
    (re.compile(r"\bd\.?\s*p\.?\s*s\.?\b", re.I), "DPS", "gaming:DPS"),
    (re.compile(r"\ba\.?\s*o\.?\s*e\.?\b", re.I), "AoE", "gaming:AoE"),
    (re.compile(r"\bn\.?\s*p\.?\s*c\.?\b", re.I), "NPC", "gaming:NPC"),
    (re.compile(r"\bp\.?\s*v\.?\s*p\.?\b", re.I), "PvP", "gaming:PvP"),
    (re.compile(r"\beye[\s-]*frames?\b", re.I), "i-frames", "gaming:i-frames"),
    (re.compile(r"\buse\s+my\s+alt\b", re.I), "use my ult", "gaming:ult"),
    (re.compile(r"\bmy\s+alt\s+is\s+ready\b", re.I), "my ult is ready", "gaming:ult"),
    (re.compile(r"\bpop\s+(?:my|your|the)\s+alt\b", re.I), "pop ult", "gaming:ult"),
    (re.compile(r"\bf\*+k\b", re.I), "f**k", "clean_profanity"),
]

# Pack-specific ASR confusion repairs (ONLY applied when that game pack is active!)
_PACK_SPECIFIC_REPAIRS: dict[str, list[tuple[re.Pattern[str], str, str]]] = {
    "nightreign_souls": [
        (re.compile(r"\bnight\s+rain\b", re.I), "Nightreign", "pack_nightreign:Nightreign"),
        (re.compile(r"\bnight\s+reign\b", re.I), "Nightreign", "pack_nightreign:Nightreign"),
        (re.compile(r"\btry\s*cephal\w*\b", re.I), "Tricephalos", "pack_nightreign:Tricephalos"),
        (re.compile(r"\btricephal\w*\b", re.I), "Tricephalos", "pack_nightreign:Tricephalos"),
        (re.compile(r"\bblackknife\b", re.I), "Black Knife", "pack_nightreign:Black_Knife"),
        (re.compile(r"\bglint\s+stone\b", re.I), "Glintstone", "pack_nightreign:Glintstone"),
        (re.compile(r"\bglint\s*tone\b", re.I), "Glintstone", "pack_nightreign:Glintstone"),
        (re.compile(r"\bflint\s*stone\s+(?:shard|staff|pebble)\b", re.I), lambda m: "Glintstone " + m.group(0).split()[-1], "pack_nightreign:Glintstone"),  # type: ignore[list-item]
        (re.compile(r"\b(?:a\s+)?single\s+star\b", re.I), "a single staff", "pack_nightreign:single_staff"),
        (re.compile(r"\b(?:get|need|want|my|another|drop|no)\s+star\b", re.I), lambda m: m.group(0)[:-4] + "staff", "pack_nightreign:staff"),  # type: ignore[list-item]
        (re.compile(r"\breduce\s+(?:kill|class|ult|skill|is|was|can)\b", re.I), lambda m: "Recluse " + m.group(0).split()[-1], "pack_nightreign:Recluse"),  # type: ignore[list-item]
        (re.compile(r"\b(?:left|right)\s+of\s+reduce\b", re.I), lambda m: m.group(0)[:-6] + "Recluse", "pack_nightreign:Recluse"),  # type: ignore[list-item]
        (re.compile(r"\bmagma\s+worm\b", re.I), "Magma Wyrm", "pack_nightreign:Magma_Wyrm"),
        (re.compile(r"\b(?:drink|use|need|no|my|out\s+of)\s+flash\b", re.I), lambda m: m.group(0)[:-5] + "flask", "pack_nightreign:flask"),  # type: ignore[list-item]
        (re.compile(r"\bnight\s+lord\b", re.I), "Nightlord", "pack_nightreign:Nightlord"),
        (re.compile(r"\bgreat\s+bow\b", re.I), "Greatbow", "pack_nightreign:Greatbow"),
        (re.compile(r"\bever\s*goal\b", re.I), "Evergaol", "pack_nightreign:Evergaol"),
        (re.compile(r"\bcomments\b(?=\s+(?:the\s+)?(?:expedition|match|run|it|now|isn't|aren't|won't|button))", re.I), "Commence", "pack_nightreign:Commence"),
        (re.compile(r"\b(press|click|hit)\s+(?:the\s+)?comments\b", re.I), r"\1 Commence", "pack_nightreign:Commence"),
    ],
    "dark_souls": [
        (re.compile(r"\bsoul'?s\s+ring\b", re.I), "Dark Souls", "pack_ds:Dark_Souls"),
        (re.compile(r"\bdark\s+soul'?s?\b", re.I), "Dark Souls", "pack_ds:Dark_Souls"),
        (re.compile(r"\bdemon\s+of\s+songs?\b", re.I), "Demon of Song", "pack_ds:Demon_of_Song"),
        (re.compile(r"\bestu[sz]\b", re.I), "Estus", "pack_ds:Estus"),
        (re.compile(r"\bbon\s+fire\b", re.I), "bonfire", "pack_ds:bonfire"),
        (re.compile(r"\bremove\s+the\s+agro\b", re.I), "pull the aggro", "pack_ds:aggro"),
        (re.compile(r"\bdeck'?s\s+increase\b", re.I), "Dex increase", "pack_ds:Dex"),
    ],
    "silksong_hollow_knight": [
        (re.compile(r"\bsilk\s+song\b", re.I), "Silksong", "pack_silksong:Silksong"),
        (re.compile(r"\bfar\s+loom\b", re.I), "Pharloom", "pack_silksong:Pharloom"),
    ],
    "tactical_fps": [
        (re.compile(r"\bwall\s+bang\b", re.I), "wallbang", "pack_fps:wallbang"),
        (re.compile(r"\bhead\s+shot\b", re.I), "headshot", "pack_fps:headshot"),
        (re.compile(r"\bone\s+tap\b", re.I), "one-tap", "pack_fps:one-tap"),
    ],
}


def _clean_ocr_phrase(raw: str) -> str:
    txt = re.sub(r"[^A-Za-z0-9\s'-]+", " ", raw or "").strip()
    txt = re.sub(r"\s+", " ", txt)
    return txt


def build_gaming_context(
    source_path: str | Path,
    visual: VisualIntelligenceManifest | None = None,
    sample_texts: list[str] | None = None,
) -> GameContextProfile:
    """Detect the active game pack(s), harvest Phase 4 OCR glossary, and build Whisper prompt terms."""
    path_obj = Path(source_path) if source_path else None
    stem = path_obj.stem if path_obj else ""
    parent_name = path_obj.parent.name if path_obj else ""
    path_blob = f"{parent_name} {stem}".lower().replace("_", " ").replace("-", " ")
    ocr_counts: Counter[str] = Counter()
    ocr_canonical: dict[str, str] = {}
    ocr_timed: list[tuple[float, str]] = []

    if visual is not None:
        for det in visual.ocr_detections:
            if det.confidence < 0.60:
                continue
            cleaned = _clean_ocr_phrase(det.text)
            if 3 <= len(cleaned) <= 36 and any(c.isalpha() for c in cleaned):
                low = cleaned.lower()
                ocr_counts[low] += 1
                ocr_canonical.setdefault(low, cleaned)
                ocr_timed.append((float(det.time_seconds), cleaned))

    ocr_terms = [ocr_canonical[low] for low, _ in ocr_counts.most_common(30)]
    detection_blob = " ".join(
        [path_blob, *ocr_terms, *(sample_texts or [])[:80]]
    ).lower()

    active_packs: list[str] = []
    pack_title = f"Gaming Commentary ({stem})" if stem else "Gaming Commentary"
    pack_id = "generic_gaming"
    pack_terms: list[str] = []

    best_score = 0
    for pid, pdata in _GAME_PACKS.items():
        triggers: list[str] = pdata["triggers"]  # type: ignore[assignment]
        # Give filename/folder triggers 4x weight so e.g. 'DS2/Demon_of_song.mp4' isn't overridden by a casual mention of Elden Ring
        path_hits = sum(1 for kw in triggers if kw.replace("_", " ") in path_blob)
        body_hits = sum(1 for kw in triggers if kw in detection_blob)
        score = path_hits * 4 + body_hits
        if score > 0:
            active_packs.append(pid)
            pack_terms.extend(pdata["terms"])  # type: ignore[arg-type]
            if score > best_score:
                best_score = score
                pack_id = pid
                base_title = str(pdata["title"])
                if "tricephalos" in detection_blob and pid == "nightreign_souls":
                    pack_title = f"{base_title} (Tricephalos Boss Run)"
                elif ("ds2" in path_blob or "demon of song" in path_blob) and pid == "dark_souls":
                    pack_title = f"Dark Souls II ({stem})" if stem else "Dark Souls II"
                else:
                    pack_title = base_title

    # Deduplicate glossary while preserving priority order (pack terms -> OCR -> universal)
    seen: set[str] = set()
    glossary: list[str] = []
    for term in [*pack_terms, *ocr_terms, *_UNIVERSAL_GAMING_TERMS]:
        low = term.lower()
        if low not in seen:
            seen.add(low)
            glossary.append(term)

    # Compact high-signal Whisper initial prompt list (top 36 terms so Whisper prompt stays under 224 tokens)
    prompt_terms: list[str] = []
    seen_p: set[str] = set()
    for term in [*ocr_terms[:12], *pack_terms[:22], *_UNIVERSAL_GAMING_TERMS[:18]]:
        low = term.lower()
        if low not in seen_p:
            seen_p.add(low)
            prompt_terms.append(term)
        if len(prompt_terms) >= 38:
            break

    return GameContextProfile(
        pack_id=pack_id,
        game_title=pack_title,
        prompt_terms=prompt_terms,
        glossary_terms=glossary,
        ocr_terms=ocr_terms,
        ocr_timed_terms=ocr_timed,
        active_packs=active_packs,
    )


def build_whisper_gaming_prompt(profile: GameContextProfile, base_prompt: str = "") -> str:
    """Format a concise, high-impact English Whisper initial_prompt tailored to the detected game."""
    lead = (
        f"Natural English translation of mixed English and Hindi gaming commentary for {profile.game_title}. "
        "Keep exact English gaming terminology: "
    )
    terms_str = ", ".join(profile.prompt_terms[:35])
    if base_prompt and len(terms_str) < 120:
        return f"{lead}{terms_str}. {base_prompt}"[:800]
    return f"{lead}{terms_str}."[:800]


def apply_gaming_term_repairs(
    text: str,
    profile: GameContextProfile,
    segment_time: float | None = None,
) -> tuple[str, list[str]]:
    """Apply universal, game-pack, and time-anchored OCR phonetic gaming term repairs."""
    cur = text
    notes: list[str] = []

    for pat, repl, tag in _UNIVERSAL_REPAIRS:
        new_cur = pat.sub(repl, cur)
        if new_cur != cur:
            cur = new_cur
            notes.append(tag)

    for pid in profile.active_packs:
        for pat, repl, tag in _PACK_SPECIFIC_REPAIRS.get(pid, []):
            new_cur = pat.sub(repl, cur)
            if new_cur != cur:
                cur = new_cur
                notes.append(tag)

    # Time-anchored OCR fuzzy repair: if an unmistakable boss/item proper noun (>=6 chars) was visible
    # on screen within +-15s and a single spoken word closely matches it (ratio >= 0.80), repair spelling!
    if segment_time is not None and profile.ocr_timed_terms:
        nearby_nouns: list[str] = []
        seen_n: set[str] = set()
        for t_ocr, phrase in profile.ocr_timed_terms:
            if abs(t_ocr - segment_time) <= 15.0:
                for tok in phrase.split():
                    if len(tok) >= 6 and tok[0].isupper() and tok.isalpha():
                        low = tok.lower()
                        if low not in seen_n:
                            seen_n.add(low)
                            nearby_nouns.append(tok)
        if nearby_nouns:
            words = cur.split(" ")
            repaired_words: list[str] = []
            for w in words:
                m = re.match(r"^([^A-Za-z]*)([A-Za-z]{5,})([^A-Za-z]*)$", w)
                if not m:
                    repaired_words.append(w)
                    continue
                pre, core, post = m.group(1), m.group(2), m.group(3)
                core_low = core.lower()
                # Skip common English words so we never overwrite valid speech
                if core_low in {
                    "because", "something", "nothing", "everything", "actually", "getting",
                    "playing", "hitting", "killing", "running", "looking", "coming", "going",
                    "attack", "power", "damage", "shield", "weapon", "please", "really",
                    "brotha", "brother", "friend", "switch", "change", "moving", "waiting",
                }:
                    repaired_words.append(w)
                    continue
                best_match: str | None = None
                best_ratio = 0.0
                for noun in nearby_nouns:
                    if noun.lower() == core_low:
                        best_match = None
                        break
                    ratio = difflib.SequenceMatcher(None, core_low, noun.lower()).ratio()
                    if ratio >= 0.82 and ratio > best_ratio:
                        best_ratio = ratio
                        best_match = noun
                if best_match is not None:
                    repaired_words.append(f"{pre}{best_match}{post}")
                    notes.append(f"ocr_fuzzy:{core}->{best_match}")
                else:
                    repaired_words.append(w)
            cur = " ".join(repaired_words)

    return cur, notes


def count_gaming_glossary_hits(text: str, profile: GameContextProfile) -> int:
    """Score how many canonical gaming terms from the active profile appear cleanly in `text`."""
    low = text.lower()
    hits = 0
    for term in profile.glossary_terms[:80]:
        t_low = term.lower()
        if len(t_low) >= 2 and re.search(rf"\b{re.escape(t_low)}\b", low):
            hits += 1
    return hits
