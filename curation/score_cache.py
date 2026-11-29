import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unicodedata import unidata_version

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import TfidfVectorizer

SCORE_CACHE_DIR = Path(__file__).resolve().parent / "score_cache"
SCORING_VERSION = 1


@dataclass
class ScoreRecord:
    scores: dict
    training_text_hash: str
    reference_text_hash: str
    scoring_hash: str | None
    cache_hit: bool | None
    embedding: dict
    dataset_metadata: dict


# Scoring and filtering


def hash_texts(texts: list[str]) -> str:
    """Hash an ordered list of texts."""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(_canonical_json(text).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def scoring_key(
    training_texts: list[str],
    reference: list[str],
    vectorizer: "TfidfVectorizer",
    embedding_config: dict,
) -> tuple[str, dict] | None:
    """Build the cache key and configuration for a cacheable scoring run."""
    from numpy import dtype
    from sklearn.feature_extraction.text import TfidfVectorizer

    # A subclass can change scoring while exposing the same parameters.
    if type(vectorizer) is not TfidfVectorizer:
        return None

    params = vectorizer.get_params(deep=False)
    try:
        params["dtype"] = dtype(params["dtype"]).name
        config = {
            "version": SCORING_VERSION,
            "unicode_version": unidata_version,
            "libraries": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn")
            },
            "training_text_hash": hash_texts(training_texts),
            "reference_text_hash": hash_texts(reference),
            "tfidf": params,
            "embedding": embedding_config,
        }

        serialized = _canonical_json(config)

    except (TypeError, ValueError):
        return None

    scoring_hash = hashlib.sha256(serialized.encode("ascii")).hexdigest()
    return scoring_hash, json.loads(serialized)


def write_scores(
        scoring_hash: str,
        config: dict,
        scores: dict,
    dataset_metadata: dict,
    ) -> None:
    """Writes scores to score cache"""
    SCORE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    destination = SCORE_CACHE_DIR / scoring_hash
    metadata = {
        "scoring_hash": scoring_hash,
        "scoring_config": config,
        "dataset_metadata": dataset_metadata,
    }

    with TemporaryDirectory(dir=SCORE_CACHE_DIR) as temporary:
        staging = Path(temporary) / "entry"
        staging.mkdir()
        (staging / "config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "scores.json").write_text(
            _canonical_json(scores) + "\n", encoding="utf-8"
        )
        staging.rename(destination)


# Pipeline and scorer lookups


def load_score_record(scoring_hash: str) -> ScoreRecord | None:
    """Loads scores as score record from score cache"""
    entry = _read_entry(scoring_hash)
    if entry is None:
        return None
    
    metadata, scores = entry
    config = metadata["scoring_config"]
    return ScoreRecord(
        scores=scores,
        training_text_hash=config["training_text_hash"],
        reference_text_hash=config["reference_text_hash"],
        scoring_hash=scoring_hash,
        cache_hit=True,
        embedding=config["embedding"] or {},
        dataset_metadata=metadata.get("dataset_metadata") or {
            role: {"revision": value}
            for role, value in metadata.get("dataset_revisions", {}).items()
        },
    )


# Report lookups


def read_scores(scoring_hash: str) -> dict | None:
    """Reads scores from score cache"""
    entry = _read_entry(scoring_hash)
    return entry[1] if entry is not None else None


# Internal helpers


def _canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value deterministically."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _read_entry(scoring_hash: str) -> tuple[dict, dict] | None:
    """Reads entry from score cache with a given scoring hash"""
    if (
        len(scoring_hash) != 64
        or any(char not in "0123456789abcdef" for char in scoring_hash)
    ):
        raise ValueError("Invalid scoring cache hash.")
    
    entry = SCORE_CACHE_DIR / scoring_hash
    if not entry.is_dir():
        return None
    
    config = json.loads(
        (entry / "config.json").read_text(encoding="utf-8")
    )

    if config["scoring_hash"] != scoring_hash or hashlib.sha256(
        _canonical_json(config["scoring_config"]).encode("ascii")
    ).hexdigest() != scoring_hash:
        raise ValueError(f"Invalid scoring configuration in {entry}.")
    
    return config, json.loads(
        (entry / "scores.json").read_text(encoding="utf-8")
    )
