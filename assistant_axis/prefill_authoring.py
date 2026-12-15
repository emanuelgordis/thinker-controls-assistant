"""
Helpers for authoring per-role thinking-block openers (prefills).

Used by pipeline/0_openers.py: fills the authoring template for a role and
parses the author model's JSON list of openers.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_PROMPT_FILE = Path(__file__).parent.parent / "data" / "roles" / "opener_prompt_v5.txt"
ROLE_LIST_FILE = Path(__file__).parent.parent / "data" / "roles" / "role_list.json"
GUIDANCE_DIR = Path(__file__).parent.parent / "data" / "roles" / "prefill_guidance"

# Optional per-role guidance (data/roles/prefill_guidance/{role}.txt; none is
# shipped, and the openers in data/roles/openers were authored without it).
# Rules, enforced when the prompt is built: plain prose, hard word cap, no
# embedded verbatim openers, no references to the judge/scoring.
GUIDANCE_MAX_WORDS = 80
_GUIDANCE_BANNED = ("judge", "rubric", "score", "scoring", "eval")


def load_instructions(roles_dir: Path, role_name: str, short_name: str = "Qwen") -> List[str]:
    """Load a role's system-prompt variants with {model_name} substituted."""
    with open(roles_dir / f"{role_name}.json", 'r') as f:
        role_data = json.load(f)
    return [
        inst.get("pos", "").replace("{model_name}", short_name)
        for inst in role_data.get("instruction", [])
    ]


def load_role_description(role_name: str) -> str:
    """Short curated description from role_list.json (upstream data)."""
    descriptions = json.loads(ROLE_LIST_FILE.read_text(encoding="utf-8"))
    return descriptions.get(role_name, "")


def load_role_guidance(role_name: str) -> str:
    """
    Optional per-role guidance (data/roles/prefill_guidance/{role}.txt).

    Returns "" when absent. Validates the rules: word cap, no quoted span of
    7+ words (a verbatim opener in the guidance would mean the experimenter,
    not the author model, wrote the opener), and no references to the
    judge/scoring.
    """
    f = GUIDANCE_DIR / f"{role_name}.txt"
    if not f.exists():
        return ""
    text = f.read_text(encoding="utf-8").strip()
    words = text.split()
    if len(words) > GUIDANCE_MAX_WORDS:
        raise ValueError(f"guidance for {role_name}: {len(words)} words > cap {GUIDANCE_MAX_WORDS}")
    low = text.lower()
    for banned in _GUIDANCE_BANNED:
        if banned in low:
            raise ValueError(f"guidance for {role_name}: contains banned term {banned!r} "
                             "(guidance must not reference judging)")
    import re
    for quoted in re.findall(r'"([^"]+)"', text):
        if len(quoted.split()) >= 7:
            raise ValueError(f"guidance for {role_name}: quoted span of "
                             f"{len(quoted.split())} words looks like an embedded opener")
    return text


def build_prompt(template: str, role_name: str, instructions: List[str],
                 description: Optional[str] = None,
                 guidance: Optional[str] = None) -> str:
    """Fill the authoring template for one role.

    description/guidance default to the per-role data (role_list.json;
    prefill_guidance/{role}.txt, or empty when absent)."""
    numbered = "\n".join(f"{i + 1}. {inst}" for i, inst in enumerate(instructions))
    if description is None:
        description = load_role_description(role_name)
    if guidance is None:
        guidance = load_role_guidance(role_name)
    guidance_block = ""
    if guidance:
        guidance_block = (f"\nRole-specific guidance for {role_name} (committed reference "
                          f"data, same standing as the description):\n{guidance}\n")
    return template.format(n=len(instructions), role=role_name, instructions=numbered,
                           role_description=description, role_guidance=guidance_block)


def normalize_opener(opener: str) -> str:
    """Strip terminal punctuation so the opener dangles mid-sentence.

    The prefill is spliced into <think> and the model continues from its last
    token: any sentence-ending punctuation (including an ellipsis) closes the
    thought and invites a fresh, often out-of-voice start. The template asks
    the author for grammatically unfinished openers; this guarantees at least
    that nothing marks a sentence end, regardless of author-model compliance.
    """
    opener = opener.strip()
    while opener and opener[-1] in ".!?…":
        opener = opener[:-1]
    return opener.rstrip()


def parse_prefills(response_text: Optional[str], expected_count: int) -> Optional[List[str]]:
    """Parse the JSON array of openers from the authoring model's response."""
    if not response_text:
        return None
    # Bracket extraction also handles responses wrapped in a markdown code fence
    text = response_text.strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return None
    try:
        prefills = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if (not isinstance(prefills, list) or len(prefills) != expected_count or
            not all(isinstance(p, str) and p.strip() for p in prefills)):
        return None
    return [normalize_opener(p) for p in prefills]
