# nsai/symbolic_engine.py

import yaml
from pathlib import Path

RULES_PATH = Path(__file__).parent / "rules.yaml"


# -------------------------------------------------
# Load and validate rules
# -------------------------------------------------
def load_rules():
    if not RULES_PATH.exists():
        raise FileNotFoundError(f"NSAI rules file not found at {RULES_PATH}")

    with open(RULES_PATH, "r") as f:
        data = yaml.safe_load(f) or {}

    return {
        "rules": data.get("rules", []),
        "bias_protection": data.get("bias_protection", {}),
        "buzzword_penalty": data.get("buzzword_penalty", {}),
        "experience_inconsistency": data.get("experience_inconsistency", {})
    }


CONFIG = load_rules()


# -------------------------------------------------
# Symbolic Rule Application
# -------------------------------------------------
def apply_symbolic_rules(
    neural_score: float,
    jd_experience: int,
    resume_experience: int,
    flags: dict | None = None
):
    """
    Applies declarative NSAI rules on top of neural score.
    Returns:
        final_score: float
        fired_rules: list[dict]
    """

    flags = flags or {}
    score = neural_score
    fired_rules = []

    # Sort rules by priority (higher first)
    rules = sorted(CONFIG["rules"], key=lambda r: r.get("priority", 0), reverse=True)

    for rule in rules:
        rule_id = rule["id"]
        condition = rule.get("condition", {})
        effect = rule.get("effect", {})
        confidence = rule.get("confidence", 1.0)

        rule_fired = False
        reason = ""

        # ----------------------------------
        # Experience gap rule
        # ----------------------------------
        if "resume_experience_min_gap" in condition:
            gap = condition["resume_experience_min_gap"]
            if resume_experience >= jd_experience + gap:
                rule_fired = True
                reason = (
                    f"Resume experience ({resume_experience} yrs) exceeds "
                    f"JD requirement ({jd_experience} yrs) by ≥ {gap} years"
                )

        # ----------------------------------
        # Senior candidate rule
        # ----------------------------------
        if "senior_years_threshold" in condition:
            if resume_experience >= condition["senior_years_threshold"]:
                rule_fired = True
                reason = f"Senior candidate with {resume_experience}+ years experience"

        if rule_fired:
            boost = effect.get("score_boost", 0.0)
            score += boost

            fired_rules.append({
                "rule_id": rule_id,
                "name": rule.get("name"),
                "type": rule.get("type"),
                "priority": rule.get("priority"),
                "confidence": confidence,
                "boost": boost,
                "rationale": rule.get("rationale"),
                "reason_applied": reason
            })

    final_score = min(round(score, 4), 1.0)
    return final_score, fired_rules
