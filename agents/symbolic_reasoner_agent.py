from nsai.symbolic_engine import apply_symbolic_rules
from utils.agent_utils import start_agent, end_agent

# ---------------------------------------------------------
# Rule classification (explicit & auditable)
# ---------------------------------------------------------
POSITIVE_RULES = {
    "experience_boost",
    "senior_relaxation"
}

NEGATIVE_RULES = {
    "low_relevant_experience",
    "experience_below_minimum",
    "experience_above_max"
}

# ---------------------------------------------------------
# Utilities
# ---------------------------------------------------------
def normalize_skill(skill: str) -> str:
    return (
        skill.lower()
        .replace("&", "and")
        .replace("-", " ")
        .replace("_", " ")
        .strip()
    )

def skill_tokens(skill):
    return set(skill.split())

def skill_overlap(jd_skills, resume_skills):
    matched, missing = set(), set()
    for jd_skill in jd_skills:
        if any(skill_tokens(jd_skill) & skill_tokens(rs) for rs in resume_skills):
            matched.add(jd_skill)
        else:
            missing.add(jd_skill)
    return matched, missing

# ---------------------------------------------------------
# Confidence Model (Balanced)
# ---------------------------------------------------------
def compute_confidence(neural_score, symbolic_overrides, hard_reject=False):
    if hard_reject:
        return 0.95

    confidence = 0.6

    # Neural clarity
    if neural_score >= 0.70:
        confidence += 0.15
    elif neural_score <= 0.4:
        confidence += 0.04

    positive_hits = len([r for r in symbolic_overrides if r in POSITIVE_RULES])
    negative_hits = len([r for r in symbolic_overrides if r in NEGATIVE_RULES])

    confidence += min(positive_hits * 0.05, 0.15)
    confidence -= min(negative_hits * 0.03, 0.09)

    confidence = max(confidence, 0.45)
    return round(min(confidence, 0.95), 2)

# ---------------------------------------------------------
# Recruiter Explanation
# ---------------------------------------------------------
def recruiter_explanation(
    decision,
    neural_score,
    missing_core_skills=None,
    fired_rules=None,
    experience_notes=None,
    jd_exp=None,
    resume_exp=None,
    relevant_exp=None
):
    reasons = []

    if missing_core_skills:
        reasons.append(
            f"Candidate lacks required core skills: {', '.join(missing_core_skills)}."
        )

    if experience_notes:
        reasons.extend(experience_notes)

    if fired_rules:
        for r in fired_rules:
            if r["rule_id"] == "experience_boost":
                reasons.append("Candidate exceeds required experience.")
            if r["rule_id"] == "senior_relaxation":
                reasons.append(
                    "Candidate qualifies under senior professional relaxation rules."
                )

    if not reasons:
        reasons.append(
            f"Overall match score ({round(neural_score,2)}) did not meet the hiring threshold."
        )

    return {
        "decision": decision,
        "summary": " ".join(reasons),
        "details": {
            "neural_score": round(neural_score, 3),
            "jd_experience_required": jd_exp,
            "candidate_total_experience": resume_exp,
            "candidate_relevant_experience": relevant_exp
        }
    }

# ---------------------------------------------------------
# Main Agent
# ---------------------------------------------------------
def run(state):
    t0 = start_agent(state, "Symbolic Reasoner")

    neural_score = float(state.get("neural_score", 0.0))
    core_skill_coverage = float(state.get("core_skill_coverage", 0.0))
    jd = state.get("jd_structured") or {}
    resume = state.get("resume_structured") or {}

    jd_min_exp = int(jd.get("min_years_experience", 0))
    jd_max_exp = jd.get("max_years_experience")

    total_exp = int(resume.get("total_years_experience", 0))
    relevant_exp = resume.get("relevant_years_experience")
    relevant_exp = total_exp if relevant_exp is None else int(relevant_exp)

    jd_core_skills = {normalize_skill(s) for s in jd.get("core_skills", [])}
    resume_skills = {normalize_skill(s) for s in (resume.get("skills") or {}).keys()}

    experience_notes = []
    symbolic_overrides = []

    # ---------------------------------------------------------
    # HARD REJECT: If core skill coverage is less than 10%
    # ---------------------------------------------------------
    matched, missing = skill_overlap(jd_core_skills, resume_skills)

    if core_skill_coverage < 0.10:
        final_score = 0.10
        decision = "REJECT"
        confidence = compute_confidence(neural_score, [], hard_reject=True)

        explanation = recruiter_explanation(
            decision, neural_score, list(missing),
            jd_exp=jd_min_exp, resume_exp=total_exp, relevant_exp=relevant_exp
        )

        state.update({
            "final_score": final_score,
            "decision": decision,
            "confidence": confidence,
            "symbolic_overrides": ["insufficient_core_skill_coverage"],
            "recruiter_explanation": explanation
        })

        end_agent(state, "Symbolic Reasoner", artifacts=explanation, start_time=t0)
        return state

    # ---------------------------------------------------------
    # Experience reasoning (relevant first)
    # ---------------------------------------------------------
    experience_penalty = 0.0

    if relevant_exp < jd_min_exp:
        if total_exp >= jd_min_exp:
            experience_penalty = 0.05
            symbolic_overrides.append("low_relevant_experience")
            experience_notes.append(
                f"Candidate meets total experience ({total_exp} yrs) "
                f"but has lower relevant experience ({relevant_exp} yrs)."
            )
        else:
            experience_penalty = 0.08
            symbolic_overrides.append("experience_below_minimum")
            experience_notes.append(
                f"Candidate does not meet minimum relevant experience ({jd_min_exp} yrs)."
            )

    if jd_max_exp and relevant_exp > jd_max_exp:
        symbolic_overrides.append("experience_above_max")
        experience_notes.append(
            "Candidate exceeds maximum experience range; may be overqualified."
        )

    # ---------------------------------------------------------
    # Symbolic rules
    # ---------------------------------------------------------
    final_score, fired_rules = apply_symbolic_rules(
        neural_score=neural_score,
        jd_experience=jd_min_exp,
        resume_experience=relevant_exp
    )

    symbolic_overrides.extend([r["rule_id"] for r in fired_rules])

    confidence = compute_confidence(neural_score, symbolic_overrides)

    # Neural floor protection
    if neural_score >= 0.70:
        final_score = max(final_score, neural_score * 0.95)

    # Confidence-aware experience penalty
    if experience_penalty > 0 and confidence >= 0.75:
        experience_penalty *= 0.5

    # ---------------------------------------------------------
    # Symbolic negative dampening (small & bounded)
    # ---------------------------------------------------------
    negative_hits = len([r for r in symbolic_overrides if r in NEGATIVE_RULES])
    positive_hits = len([r for r in symbolic_overrides if r in POSITIVE_RULES])

    symbolic_penalty = min(negative_hits * 0.03, 0.10)
    symbolic_penalty *= max(0.0, 1 - positive_hits * 0.3)

    # Unified penalty
    combined_penalty = min(experience_penalty + symbolic_penalty, 0.25)

    if neural_score >= 0.80:
        final_score = final_score - combined_penalty * 0.7
    elif neural_score >= 0.70:
        final_score = final_score - combined_penalty
    else:
        final_score = final_score * (1 - combined_penalty)

    final_score = round(min(max(final_score, 0.0), 1.0), 3)

    # ---------------------------------------------------------
    # Decision
    # ---------------------------------------------------------
    if final_score >= 0.65:
        decision = "SHORTLIST"
    elif final_score >= 0.50:
        decision = "REVIEW"
    else:
        decision = "REJECT"

    if decision == "REJECT" and confidence < 0.6 and neural_score >= 0.45:
        decision = "REVIEW"

    explanation = recruiter_explanation(
        decision, neural_score, fired_rules=fired_rules,
        experience_notes=experience_notes,
        jd_exp=jd_min_exp, resume_exp=total_exp, relevant_exp=relevant_exp
    )

    state.update({
        "final_score": final_score,
        "decision": decision,
        "confidence": confidence,
        "symbolic_overrides": symbolic_overrides,
        "recruiter_explanation": explanation,
        "core_skill_coverage": round(core_skill_coverage, 2),
        "experience_penalty": experience_penalty,
        "symbolic_penalty": symbolic_penalty,
        "combined_penalty": combined_penalty
    })

    end_agent(
        state,
        "Symbolic Reasoner",
        artifacts={
            "final_score": final_score,
            "decision": decision,
            "confidence": confidence,
            "symbolic_overrides": symbolic_overrides,
            "experience_penalty": experience_penalty,
            "symbolic_penalty": symbolic_penalty,
            "combined_penalty": combined_penalty
        },
        start_time=t0
    )

    return state
