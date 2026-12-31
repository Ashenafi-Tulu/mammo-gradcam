"""Rule-based decision support (proposal §3.4, RQ4).

Probability -> one of four BI-RADS-style categories -> next step + Ethiopian referral pathway.
Clinical red flags may RAISE a category but never lower it. A worklist ranks cases by urgency.
The cut-offs below are starting values and must be set on validation data and agreed with clinicians.
"""
from __future__ import annotations

from dataclasses import dataclass

CATEGORIES = [
    # (upper probability limit, category, BI-RADS analogue, next step, referral pathway, urgency rank)
    (0.10, "Low suspicion", "BI-RADS 1-2", "Routine screening / follow-up",
     "Manage at primary or general hospital level", 1),
    (0.30, "Probably benign", "BI-RADS 3", "Short-interval follow-up mammogram or ultrasound in 6 months",
     "Follow-up at general hospital; refer if change", 2),
    (0.70, "Suspicious", "BI-RADS 4", "Tissue sampling (biopsy) recommended",
     "Refer to a referral hospital with pathology services", 3),
    (1.01, "Highly suggestive of malignancy", "BI-RADS 5", "Urgent biopsy and oncology work-up",
     "Urgent referral to a comprehensive specialized hospital / oncology centre", 4),
]

RED_FLAGS = {
    "palpable_lump": "Palpable lump",
    "skin_changes": "Skin dimpling / peau d'orange",
    "nipple_discharge": "Bloody nipple discharge",
    "nipple_retraction": "New nipple retraction",
    "axillary_nodes": "Enlarged axillary lymph nodes",
}


@dataclass
class Recommendation:
    probability: float
    category: str
    birads: str
    next_step: str
    referral: str
    urgency: int
    raised_by_red_flags: bool


def categorize(prob: float, red_flags: list[str] | None = None, cutoffs=CATEGORIES) -> Recommendation:
    idx = next(i for i, c in enumerate(cutoffs) if prob < c[0])
    raised = False
    if red_flags:
        new = min(max(idx, 2), len(cutoffs) - 1) if len(red_flags) == 1 else len(cutoffs) - 1
        if new > idx:  # raise only, never lower
            idx, raised = new, True
    _, cat, br, step, ref, urg = cutoffs[idx]
    return Recommendation(prob, cat, br, step, ref, urg, raised)


def worklist(cases: list[dict]) -> list[dict]:
    """cases: [{'case_id', 'probability', 'red_flags': [...]}, ...] -> sorted most urgent first."""
    out = []
    for c in cases:
        r = categorize(c["probability"], c.get("red_flags"))
        out.append({**c, **r.__dict__})
    return sorted(out, key=lambda d: (-d["urgency"], -d["probability"]))
