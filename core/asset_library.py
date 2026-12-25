"""Local-first SQLite + TF-IDF cosine semantic Meme & Sound-Effect Asset Library (Phase 9)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import wave
from collections import Counter
from pathlib import Path
from typing import Any

from schemas.phase9 import AssetCategory, AssetMetadata, AssetSearchHit, EmotionalTone

_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".gif"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

_EXPLICIT_PATTERNS = re.compile(
    r"\b(f[\s_*]?ck|f[\s_*]?cked|fk|sh[\s_*]?t|b[\s_*]?tch|n[\s_*]?gga|mf|wtf|asf|bush[\s_*]?t|bloody bastard|gay)\b",
    re.IGNORECASE,
)

_TONE_RULES: list[tuple[EmotionalTone, list[str], list[str]]] = [
    (
        # Super-literal niche meme SFX: keep in "neutral" with narrow literal context so they
        # ONLY trigger when the dialogue literally mentions kissing/eating/sleeping/birds/etc.
        "neutral",
        [
            "kissing", "love moment", "cartoon eating", "eating bite", "slurp", "snoring",
            "step bro", "yamete", "helicopter", "i am a bird", "toyota", "pakistan",
            "bugatti", "cut g", "deez", "water drop", "quack", "beep", "coming fast",
            "raining", "ketty perry", "fine", "eye blink", "goodnight girl", "running like",
        ],
        ["literal_meme_match"],
    ),
    (
        "fail_death",
        [
            "death", "dead", "die", "dying", "mission failed", "denied", "wrong", "error",
            "shut down", "disconnected", "bruh", "nope", "aww", "sadge", "oof", "ugh",
            "damage", "bone crack", "mission abort", "prepare to die", "it was that moment",
            "fucked up", "f_cked up", "lagging", "door stuck", "ambulance", "help me",
            "help tyler", "needs some milk", "no god please no", "no no no", "oh no",
            "not good", "disc scratch", "record scratch", "bye",
        ],
        ["death", "fail", "mistake", "wrong", "loss", "awkward_fail", "lag"],
    ),
    (
        "victory_hype",
        [
            "perfect", "lets go", "let's go", "let's do this", "easy", "nice", "good job",
            "correct", "ding", "coin", "ladies and gentleman", "we got him", "ko",
            "finish him", "headshot", "wombo combo", "inhuman reaction", "target neutralized",
            "messi", "beautiful", "incredible", "wow", "waw", "yooo", "yolo", "check this out",
            "over 9000", "gotcha", "career", "supa hot", "money", "got you", "roger",
        ],
        ["victory", "clutch", "kill", "headshot", "hype", "celebration", "payoff"],
    ),
    (
        "shock",
        [
            "surprised", "surprise", "shocked", "vine boom", "nani", "oi", "huh", "what",
            "wth", "wtf", "wait a minute", "woah", "scream", "fbi open up",
            "what is that", "what the hell", "what is he doing", "who are you",
        ],
        ["surprise", "shock", "scream", "unexpected", "plot_twist", "reaction"],
    ),
    (
        "combat_impact",
        [
            "slap", "punch", "bonk", "sword", "gun", "rocket", "shotgun", "grenade",
            "hadouken", "pan", "among us kill", "minecraft damage", "muda", "yeet",
            "throw", "boom", "scra", "fire in the hole", "enemy spotted", "target acquired",
            "teleport", "ninja", "get over here", "go go go", "fast",
        ],
        ["combat_hit", "action", "impact", "attack", "fight", "parry"],
    ),
    (
        "confusion",
        [
            "da dog doin", "not that guy", "are you crazy", "are you mad", "trippin",
            "stupid", "bully me", "what happened", "something aint right", "quick maths",
            "do you ever look", "patience", "aiming at", "daddy chill",
        ],
        ["confusion", "funny_quote", "banter", "sarcasm", "question"],
    ),
    (
        "funny_absurd",
        [
            "laugh", "lol", "hehe", "clown", "slip", "sike", "joking", "bababoey",
            "shut up", "stop", "it is what it is", "go crazy", "hot hot",
        ],
        ["laughter", "funny_quote", "humor", "meme_moment", "banter"],
    ),
    (
        "tension_warning",
        [
            "backup", "last one", "watch your jet", "don't do it", "better stop", "end you",
            "happening", "little friend", "back here", "help me", "oh no",
        ],
        ["tension", "warning", "boss_intro", "danger", "setup", "panic"],
    ),
]


def _tokenize_semantic(text: str) -> list[str]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    tokens = list(words)
    # Add bigrams for multi-word meme concepts ("vine boom", "mission failed", "headshot")
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]}_{words[i + 1]}")
    # Add short word stems / prefixes for morphological overlap
    for w in words:
        if len(w) >= 5:
            tokens.append(w[:4])
    return tokens


def infer_asset_metadata(
    file_path: Path,
    category: AssetCategory,
    title_override: str | None = None,
    duration_override: float | None = None,
    peak_dbfs_override: float | None = None,
    license_override: str | None = None,
) -> AssetMetadata:
    """Deterministically infer tone, contexts, intensity, and explicit flag from filename & audio header."""
    title = (title_override or file_path.stem).strip()
    norm = re.sub(r"[_\-]+", " ", title.lower())
    explicit = bool(_EXPLICIT_PATTERNS.search(norm))

    tone: EmotionalTone = "neutral"
    contexts: list[str] = ["general_sfx"]
    for cand_tone, keywords, ctx_list in _TONE_RULES:
        if any(kw in norm for kw in keywords):
            tone = cand_tone
            contexts = list(ctx_list)
            break

    # Determine duration from override or WAV header (instant, zero subprocess)
    dur = duration_override
    if dur is None and file_path.suffix.lower() == ".wav" and file_path.is_file():
        try:
            with wave.open(str(file_path), "rb") as wf:
                sr = wf.getframerate() or 48000
                dur = round(wf.getnframes() / float(sr), 3)
        except Exception:
            dur = 1.5
    if dur is None:
        dur = 2.0

    peak_db = peak_dbfs_override if peak_dbfs_override is not None else -6.0
    # Short punchy hits (<1.8s) or loud peaks score higher intensity
    dur_factor = 0.85 if dur <= 2.0 else (0.65 if dur <= 4.5 else 0.50)
    loud_factor = min(1.0, max(0.2, (peak_db + 30.0) / 30.0))
    intensity = round(min(1.0, max(0.15, 0.55 * dur_factor + 0.45 * loud_factor)), 2)

    is_gs = "green" in norm or "greenscreen" in norm or "chroma" in norm
    tags = sorted(set(re.findall(r"[a-z0-9]+", norm) + [tone] + contexts))

    stable_hash = hashlib.sha1(str(file_path.resolve()).lower().encode("utf-8")).hexdigest()[:10]
    prefix = "sfx" if category == "sound_effect" else "meme"
    desc = f"{title} ({tone.replace('_', ' ')} {category.replace('_', ' ')}; contexts: {', '.join(contexts)})"

    return AssetMetadata(
        asset_id=f"{prefix}_{stable_hash}",
        title=title,
        filename=file_path.name,
        file_path=str(file_path.resolve()),
        category=category,
        description=desc,
        duration_seconds=max(0.05, float(dur)),
        emotional_tone=tone,
        intensity=intensity,
        suitable_contexts=contexts,
        tags=tags,
        is_greenscreen=is_gs,
        explicit_language=explicit,
        peak_dbfs=round(float(peak_db), 2),
        license_info=license_override or "user_local_asset",
    )


class AssetLibrary:
    """SQLite-backed Meme & SFX Asset Library with local TF-IDF cosine semantic retrieval."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._idf: dict[str, float] = {}
        self._doc_vecs: dict[str, dict[str, float]] = {}
        self._assets_cache: dict[str, AssetMetadata] = {}

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    emotional_tone TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    explicit_language INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_assets(self, items: list[AssetMetadata]) -> int:
        if not items:
            return 0
        with self._connect() as conn:
            for item in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO assets (
                        asset_id, title, filename, file_path, category,
                        emotional_tone, duration_seconds, explicit_language, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.asset_id,
                        item.title,
                        item.filename,
                        item.file_path,
                        item.category,
                        item.emotional_tone,
                        item.duration_seconds,
                        1 if item.explicit_language else 0,
                        item.model_dump_json(),
                    ),
                )
            conn.commit()
        self._rebuild_vector_index()
        return len(items)

    def sync_directories(
        self,
        sfx_dirs: list[Path],
        meme_dirs: list[Path],
        music_dirs: list[Path] | None = None,
    ) -> int:
        """Scan configured local folders non-destructively and index all valid assets into SQLite."""
        discovered: list[AssetMetadata] = []
        seen_paths: set[str] = set()

        def _scan_dir(folder: Path, default_cat: AssetCategory) -> None:
            if not folder.is_dir():
                return
            manifest_lookup: dict[str, dict[str, Any]] = {}
            manifest_file = folder / "manifest.json"
            if manifest_file.is_file():
                try:
                    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
                    for entry in raw.get("assets") or []:
                        fn = str(entry.get("filename") or "").lower()
                        if fn:
                            manifest_lookup[fn] = entry
                except Exception:
                    pass

            for file_path in sorted(folder.rglob("*")):
                if not file_path.is_file():
                    continue
                ext = file_path.suffix.lower()
                cat: AssetCategory | None = None
                if ext in _AUDIO_EXTS:
                    cat = "music" if default_cat == "music" else "sound_effect"
                elif ext in _VIDEO_EXTS:
                    cat = "meme_video"
                elif ext in _IMAGE_EXTS:
                    cat = "meme_image"
                else:
                    continue

                key = str(file_path.resolve()).lower()
                if key in seen_paths:
                    continue
                seen_paths.add(key)

                m_info = manifest_lookup.get(file_path.name.lower(), {})
                meta = infer_asset_metadata(
                    file_path=file_path,
                    category=cat,
                    title_override=m_info.get("title"),
                    duration_override=m_info.get("duration_s"),
                    peak_dbfs_override=m_info.get("peak_dbfs"),
                    license_override=m_info.get("license"),
                )
                discovered.append(meta)

        for d in sfx_dirs:
            _scan_dir(d, "sound_effect")
        for d in meme_dirs:
            _scan_dir(d, "meme_video")
        for d in (music_dirs or []):
            _scan_dir(d, "music")

        # Prune stale DB entries whose files no longer exist on disk
        with self._connect() as conn:
            rows = conn.execute("SELECT asset_id, file_path FROM assets").fetchall()
            stale_ids = [aid for aid, fpath in rows if not Path(fpath).is_file()]
            if stale_ids:
                conn.executemany("DELETE FROM assets WHERE asset_id = ?", [(i,) for i in stale_ids])
                conn.commit()

        self.upsert_assets(discovered)
        return len(discovered)

    def list_assets(self, category: AssetCategory | None = None) -> list[AssetMetadata]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT metadata_json FROM assets WHERE category = ? ORDER BY title",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT metadata_json FROM assets ORDER BY title").fetchall()
        return [AssetMetadata.model_validate_json(r[0]) for r in rows]

    def _rebuild_vector_index(self) -> None:
        assets = self.list_assets()
        self._assets_cache = {a.asset_id: a for a in assets}
        doc_tokens: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()

        for a in assets:
            bag = " ".join(
                [a.title, a.title, a.description, a.emotional_tone.replace("_", " "), *a.suitable_contexts, *a.tags]
            )
            counts = Counter(_tokenize_semantic(bag))
            doc_tokens[a.asset_id] = counts
            for tok in counts:
                df[tok] += 1

        n_docs = max(1, len(assets))
        self._idf = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()}
        self._doc_vecs = {}
        for aid, counts in doc_tokens.items():
            vec = {tok: (1.0 + math.log(cnt)) * self._idf.get(tok, 1.0) for tok, cnt in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs[aid] = {tok: val / norm for tok, val in vec.items()}

    def search(
        self,
        query: str,
        category: AssetCategory | None = None,
        desired_tone: EmotionalTone | None = None,
        max_duration_seconds: float | None = None,
        youtube_safe_only: bool = True,
        exclude_ids: set[str] | None = None,
        top_k: int = 5,
    ) -> list[AssetSearchHit]:
        """Retrieve contextually matching assets using TF-IDF cosine similarity + tone/context alignment."""
        if not self._assets_cache:
            self._rebuild_vector_index()
        if not self._assets_cache:
            return []

        q_counts = Counter(_tokenize_semantic(query))
        q_vec = {tok: (1.0 + math.log(cnt)) * self._idf.get(tok, 1.0) for tok, cnt in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {tok: val / q_norm for tok, val in q_vec.items()}

        excluded = exclude_ids or set()
        hits: list[AssetSearchHit] = []
        for aid, asset in self._assets_cache.items():
            if aid in excluded:
                continue
            if category and asset.category != category:
                continue
            if youtube_safe_only and asset.explicit_language:
                continue
            if max_duration_seconds is not None and asset.duration_seconds > max_duration_seconds:
                continue
            if not Path(asset.file_path).is_file():
                continue

            d_vec = self._doc_vecs.get(aid, {})
            cos_sim = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            cos_sim = max(0.0, min(1.0, cos_sim))

            tone_bonus = 0.25 if (desired_tone and asset.emotional_tone == desired_tone) else 0.0
            total = round(cos_sim + tone_bonus, 4)
            if total <= 0.05:
                continue

            reason = f"sim={cos_sim:.2f}" + (f" + tone({desired_tone})" if tone_bonus > 0 else "")
            hits.append(
                AssetSearchHit(
                    asset=asset,
                    semantic_score=round(cos_sim, 4),
                    tone_bonus=tone_bonus,
                    total_score=total,
                    match_reason=reason,
                )
            )

        hits.sort(key=lambda h: (-h.total_score, h.asset.duration_seconds, h.asset.title))
        return hits[:top_k]
