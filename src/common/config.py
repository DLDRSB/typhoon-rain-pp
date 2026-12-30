"""Config loading utilities.

PyYAML is used when available; otherwise a tiny block-style YAML subset parser
keeps the repo runnable on a bare Python 3.9+ install. The fallback supports
exactly the constructs used by this repository's ``config.yaml``: nested
mappings, block lists, scalars, full-line and inline comments. No anchors,
multi-line strings, or inline collections.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


class ConfigError(RuntimeError):
    """Raised for unreadable or invalid configuration."""


def _parse_scalar(text: str):
    t = text.strip()
    if not t:
        return None
    if (t.startswith('"') and t.endswith('"') and len(t) >= 2) or (
        t.startswith("'") and t.endswith("'") and len(t) >= 2
    ):
        return t[1:-1]
    low = t.lower()
    if low in ("null", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        pass
    return t


def _strip_inline_comment(value: str) -> str:
    """Remove a trailing ' # comment'. Quoted values end at their closing
    quote (this config's quoted scalars never contain quote characters)."""
    if value.startswith('"') or value.startswith("'"):
        q = value[0]
        end = value.find(q, 1)
        return value[:end + 1] if end != -1 else value
    idx = value.find(" #")
    return value[:idx].rstrip() if idx != -1 else value


def mini_yaml(text: str):
    """Parse the block-style YAML subset used by config.yaml (no PyYAML needed)."""
    root: dict = {}
    # Stack of (indent, mapping) for open blocks; sentinel covers the root.
    stack: list[tuple[int, dict]] = [(-1, root)]
    last_key = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()

        # Close any open blocks at deeper indentation than this line.
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()

        if line.startswith("- "):
            # A list item belongs to the most recent 'key:' placeholder, which
            # sits one level up as an empty dict; convert it into a list.
            if last_key is None or len(stack) < 2 or stack[-1][1] != {}:
                raise ConfigError(f"list item without a parent key: {raw!r}")
            parent = stack[-2][1]
            cur = parent.get(last_key)
            if cur is None or (isinstance(cur, dict) and cur == {} and cur is stack[-1][1]):
                cur = []
                parent[last_key] = cur
            if not isinstance(cur, list):
                raise ConfigError(f"list item under non-list key: {last_key!r}")
            cur.append(_parse_scalar(_strip_inline_comment(line[2:])))
            continue

        if ":" not in line:
            raise ConfigError(f"cannot parse line: {raw!r}")
        key, _, value = line.partition(":")
        key = key.strip()
        value = _strip_inline_comment(value.strip())
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
            last_key = key
        else:
            parent[key] = _parse_scalar(value)
            last_key = key
    return root


def validate_config(cfg: dict) -> dict:
    """Fail loudly on missing keys or forbidden settings (scientific guardrails)."""
    def require(path: list, getter):
        node = cfg
        for key in path:
            if not isinstance(node, dict) or key not in node:
                raise ConfigError(f"config missing required key: {'.'.join(path)}")
            node = node[key]
        if getter is not None:
            getter(node)

    dom = cfg.get("domain") or {}
    for key in ("lat_min", "lat_max", "lon_min", "lon_max", "anchor_filter"):
        if key not in dom:
            raise ConfigError(f"config missing required key: domain.{key}")
    if dom.get("anchor_filter") is not None:
        raise ConfigError(
            "domain.anchor_filter must be null (full Philippine domain; "
            "no Eastern Visayas or other sub-region anchor allowed in Week 1)"
        )

    sc = cfg.get("splits") or {}
    for split in ("train", "val", "test", "ops"):
        span = sc.get(split)
        if not isinstance(span, dict) or "start_year" not in span or "end_year" not in span:
            raise ConfigError(f"config missing required key: splits.{split}.start_year/end_year")
    for key in ("ops_cycle_utc", "gefs11_cutoff"):
        if key not in sc:
            raise ConfigError(f"config missing required key: splits.{key}")

    ib = cfg.get("ibtracs") or {}
    for key in ("wind_1min_to_10min_factor", "intensity_ceiling_kmh", "clip_185_kmh",
                "pagasa_thresholds_kmh", "primary_urls", "fallback_urls"):
        if key not in ib:
            raise ConfigError(f"config missing required key: ibtracs.{key}")
    if ib.get("clip_185_kmh"):
        raise ConfigError(
            "ibtracs.clip_185_kmh must be false: clipping at 185 km/h is "
            "forbidden by design (only the >= 300 km/h ceiling is allowed)"
        )
    factor = float(ib.get("wind_1min_to_10min_factor") or 0.0)
    if not 0.5 <= factor <= 1.0:
        raise ConfigError("ibtracs.wind_1min_to_10min_factor must be in [0.5, 1.0]")

    if "accumulation_windows_hours" not in (cfg.get("rainfall") or {}):
        raise ConfigError("config missing required key: rainfall.accumulation_windows_hours")

    tr = cfg.get("tracking") or {}
    for key in ("provider", "project", "offline", "env_gate"):
        if key not in tr:
            raise ConfigError(f"config missing required key: tracking.{key}")
    return cfg


def load_config(path=None) -> dict:
    """Load config.yaml with PyYAML if available, else the built-in mini-parser."""
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except ImportError:
        data = mini_yaml(text)
    if not isinstance(data, dict):
        raise ConfigError(f"config did not parse to a mapping: {p}")
    return validate_config(data)


def utc_now_iso() -> str:
    """Current UTC timestamp in ISO-8601 'Z' form (shared by all scripts)."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    """Streamed SHA-256 of a file (hex digest)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
