import re
from argparse import ArgumentTypeError
from datetime import datetime, timezone


def parse_run_kind(kind: str) -> str:
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", kind):
        raise ArgumentTypeError("Use lowercase ASCII letters, digits, and single hyphens between words.")
    if len(kind) > 32:
        raise ArgumentTypeError("Run kind must be at most 32 characters.")
    return kind


def make_run_id(kind: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{parse_run_kind(kind)}-{timestamp}"
