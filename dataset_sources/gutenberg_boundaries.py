"""Use individually reviewed Unicode ranges from immutable Gutenberg source packages."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

MANIFEST = Path(__file__).with_name("gutenberg-body-ranges.json")


@lru_cache(maxsize=4)
def _load(path, modified):
    return json.loads(path.read_bytes())


def decisions():
    return _load(MANIFEST, MANIFEST.stat().st_mtime_ns)


def reviewed_blocks(raw, record_id, decision, value, wrapper_start, wrapper_end):
    """Keep original Unicode offsets and stop segmentation at every omitted interval."""
    if hashlib.sha256(raw).hexdigest() != decision["expected_file_sha256"]:
        raise ValueError("reviewed Gutenberg asset has changed: " + record_id)
    ranges = decision["ranges"]
    hashes = decision["retained_sha256"]
    if len(hashes) != len(ranges):
        raise ValueError("missing reviewed range digest: " + record_id)
    previous_end = wrapper_start
    blocks = []
    for (start, stop), digest in zip(ranges, hashes, strict=True):
        if not (previous_end <= start < stop <= wrapper_end):
            raise ValueError("range outside Gutenberg body or overlapping: " + record_id)
        part = value[start:stop]
        if hashlib.sha256(part.encode()).hexdigest() != digest:
            raise ValueError("reviewed Gutenberg span has changed: " + record_id)
        first = True
        position = 0
        for separator in re.finditer(r"\n\s*\n|\Z", part):
            paragraph = part[position : separator.start()]
            if paragraph.strip():
                left = start + position + len(paragraph) - len(paragraph.lstrip())
                right = start + position + len(paragraph.rstrip())
                blocks.append(
                    {
                        "locator": f"body/source-chars[{left}:{right}]",
                        "text": " ".join(paragraph.split()),
                        "type": "source_text",
                        "speaker": None,
                        "break_before": first and bool(blocks) and start != previous_end,
                    }
                )
                first = False
            position = separator.end()
        previous_end = stop
    return blocks
