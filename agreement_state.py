"""Incremental common-ground state for text-only referential conventions.

The proposal detector below is deliberately scoped to the *explicit naming patterns*
of the v0.1 synthetic pilot. It is not a general dialogue-act parser. No gold
answers or condition labels are used by the predicted-memory pipeline.
"""
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

STATUSES = {"C", "P", "R", "S"}  # confirmed, pending, rejected, superseded


@dataclass
class Convention:
    label: str
    entity: str
    proposer: str
    responder: str
    status: str
    proposed_at: int
    replied_at: int
    superseded_at: Optional[int] = None


def apply_events(state: list[Convention], events: Iterable[tuple]) -> list[Convention]:
    """Apply observed dialogue events in temporal order; pending never supersedes.

    Each event is (label, entity, proposer, responder, C|P|R, proposal_turn,
    reply_turn). We record history as well as the current accepted mapping.
    """
    output = [Convention(**vars(r)) for r in state]
    for label, entity, proposer, responder, status, proposal, reply in sorted(events, key=lambda e: (e[5], e[6])):
        if status not in {"C", "P", "R"} or proposer == responder:
            raise ValueError(f"Invalid event: {(label, entity, proposer, responder, status, proposal, reply)}")
        existing = next((r for r in output if r.label == label and r.entity == entity and r.proposed_at == proposal), None)
        if existing is not None:
            # Retrying the same event is idempotent; do not overwrite an accepted record.
            continue
        if status == "C":
            for r in output:
                if r.label == label and r.status == "C" and r.entity != entity:
                    r.status, r.superseded_at = "S", reply
        output.append(Convention(label, entity, proposer, responder, status, proposal, reply))
    return output


def current_referent(state: list[Convention], label: str) -> Optional[str]:
    active = [r for r in state if r.label == label and r.status == "C"]
    if len(active) > 1:
        raise ValueError(f"Multiple active referents for {label}")
    return active[0].entity if active else None


def render_state(state: list[Convention]) -> str:
    """State-first serialization: *active* agreements are not confused with proposals."""
    if not state:
        return "No referential conventions recorded."
    lines = ["COMMON GROUND: only ACTIVE mappings are agreed; PENDING is NOT agreed."]
    labels = sorted({r.label for r in state})
    for label in labels:
        current = current_referent(state, label)
        lines.append(f"{label} ACTIVE: {current if current is not None else 'UNRESOLVED'}")
        entries = sorted((r for r in state if r.label == label), key=lambda r: r.proposed_at)
        for r in entries:
            mark = {"C": "CONFIRMED", "P": "PENDING (NOT AGREED)", "R": "REJECTED", "S": "SUPERSEDED"}[r.status]
            lines.append(f"  {mark}: {r.entity} ({r.proposer}->{r.responder}, t{r.proposed_at}/{r.replied_at})")
    return "\n".join(lines)


def fit_state(state: list[Convention], count: Callable[[str], int], budget: int = 256) -> list[Convention]:
    """Discard less valuable old records before current agreements.

    Return a self-contained state; evidence pointers cannot retrieve raw dialogue.
    """
    selected = [Convention(**vars(r)) for r in state]
    while count(render_state(selected)) > budget and selected:
        # Prefer dropping superseded/rejected, then older pending, then confirmed.
        rank = {"S": 0, "R": 0, "P": 1, "C": 2}
        oldest = min(range(len(selected)), key=lambda i: (rank[selected[i].status], selected[i].replied_at))
        selected.pop(oldest)
    if count(render_state(selected)) > budget:
        raise ValueError(f"Memory header exceeds budget {budget}")
    return selected


def parse_status(text: str) -> Optional[str]:
    """Accept one explicit label, not an arbitrary substring like 'not confirmed'."""
    cleaned = text.strip().strip('`').strip().upper()
    aliases = {"C":"C", "CONFIRMED":"C", "ACCEPTED":"C", "YES":"C",
               "R":"R", "REJECTED":"R", "NO":"R",
               "P":"P", "PENDING":"P", "UNRESOLVED":"P", "UNDECIDED":"P"}
    return aliases.get(cleaned)


def status_prompt(proposal: str, reply: str, current_state: str) -> str:
    return ("Classify whether the OTHER speaker accepts a proposed temporary name. "
            "Return EXACTLY one letter: C (accepted), R (rejected), or P (undecided/pending). "
            "Acknowledging hearing is not necessarily acceptance. "
            "A pending revision does not revoke an existing accepted name.\n"
            f"Previous common ground:\n{current_state}\n"
            f"PROPOSAL: {proposal}\nRESPONSE: {reply}\nSTATUS:")


def _proposal_label(text: str, entity: str) -> Optional[str]:
    # Deliberately limited to explicit v0.1 synthetic examples, not gold labels.
    escaped = re.escape(entity)
    patterns = [
        rf"\buse\s+(?P<label>[A-Z][A-Za-z0-9_-]*)\s+(?:as|to|for)\b",
        rf"\bcall\s+{escaped}\s+(?P<label>[A-Z][A-Za-z0-9_-]*)\b",
        rf"\bsuggestion is\s+(?P<label>[A-Z][A-Za-z0-9_-]*)\s+for\b",
        rf"\bmapping:\s*(?P<label>[A-Z][A-Za-z0-9_-]*)\s+for\b",
        rf"\b(?P<label>[A-Z][A-Za-z0-9_-]*)\s+(?:refer to|as the short name for)\b",
        rf"\b(?P<label>[A-Z][A-Za-z0-9_-]*)\s+for\s+{escaped}\b",
        rf"\bcall\s+{escaped}\s+(?P<label>[A-Z][A-Za-z0-9_-]*)\b",
    ]
    for pat in patterns:
        match = re.search(pat, text)
        if match:
            return match.group('label')
    return None


def detect_explicit_proposals(block: str, entities: list[str]) -> list[tuple]:
    """Return candidate proposal/reply pairs without looking at their outcome.

    Proposal: (label, entity, proposer, responder, proposal_turn, reply_turn,
    proposal_text, response_text). Input is numbered text with speaker prefixes.
    Unrecognized templates are *not* assigned guessed referents or statuses.
    """
    turns = {}
    for line in block.splitlines():
        match = re.match(r"^(\d+)\.\s+([AB]):\s+(.*)$", line)
        if match:
            turns[int(match.group(1))] = (match.group(2), match.group(3))
    proposals = []
    for p in sorted(turns):
        if p + 1 not in turns:
            continue
        proposer, text = turns[p]
        # Pilot-only proposal templates; avoid classifying replies as proposals.
        if not re.match(r"(?i)^(?:could we|i propose|for the sake|i.d like us|for a separate|for our final|one alternative proposal|regardless of earlier suggestions|i want to propose)", text):
            continue
        responder, reply = turns[p + 1]
        if proposer == responder:
            continue
        mentions = [entity for entity in entities if entity.casefold() in text.casefold()]
        if len(mentions) > 1:
            # A revision can mention both old and new objects. Prefer the
            # object named in the NEW proposal ("label for Entity").
            matches_after_for = [e for e in mentions if re.search(r"\b(?:for|refer to)\s+" + re.escape(e) + r"\b", text)]
            mentions = matches_after_for if len(matches_after_for) == 1 else mentions
        if len(mentions) != 1:
            continue
        entity = mentions[0]
        label = _proposal_label(text, entity)
        if label:
            proposals.append((label, entity, proposer, responder, p, p + 1,
                              f"{proposer}: {text}", f"{responder}: {reply}"))
    return proposals
