from utils.agent_utils import start_agent, end_agent

# --------------------------------------------------
# Human-readable rule translations (non-technical)
# --------------------------------------------------
RULE_EXPLANATIONS = {
    "low_relevant_experience": "relevant experience is lower than preferred",
    "experience_below_minimum": "minimum experience requirement was not fully met",
    "experience_above_max": "experience exceeds the preferred range",
    "experience_boost": "experience positively reinforced the match",
    "senior_relaxation": "seniority-based flexibility was applied",
    "missing_core_skill": "core skill requirements were not sufficiently met"
}

def run(state):
    """
    Decision Explanation Agent

    Produces recruiter-facing, audit-safe explanations
    WITHOUT re-computing scores or mutating decisions.
    """

    t0 = start_agent(state, "Decision Explainer")

    # --------------------------------------------------
    # Defensive extraction (single source of truth)
    # --------------------------------------------------
    neural_score = round(float(state.get("neural_score", 0.0)), 3)
    final_score = round(float(state.get("final_score", 0.0)), 3)

    decision = state.get("decision") or state.get("final_decision")
    confidence = round(float(state.get("confidence", 0.0)), 2)

    symbolic_overrides = state.get("symbolic_overrides", [])
    neural_signals = state.get("neural_signals", {})
    core_skill_coverage = state.get("core_skill_coverage")  # NEW

    jd = state.get("jd_structured", {}) or {}
    resume = state.get("resume_structured", {}) or {}

    jd_min_exp = jd.get("min_years_experience")
    jd_max_exp = jd.get("max_years_experience")

    total_exp = resume.get("total_years_experience")
    relevant_exp = resume.get("relevant_years_experience")

    # --------------------------------------------------
    # Human-readable reasoning construction
    # --------------------------------------------------
    reasoning = []

    # ---------------------------
    # Neural interpretation
    # ---------------------------
    if neural_score >= 0.75:
        neural_text = "strong"
    elif neural_score >= 0.6:
        neural_text = "moderate"
    else:
        neural_text = "weak"

    reasoning.append(
        f"The neural similarity score of {neural_score} indicates {neural_text} "
        "semantic alignment between the resume and the job requirements."
    )

    # ---------------------------
    # Core skill coverage (CRITICAL)
    # ---------------------------
    if core_skill_coverage is not None:
        pct = round(core_skill_coverage * 100)
        if core_skill_coverage < 0.25:
            reasoning.append(
                f"The candidate meets only {pct}% of the role’s core skill requirements, "
                "which is insufficient for this position."
            )
        elif core_skill_coverage < 0.4:
            reasoning.append(
                f"The candidate meets approximately {pct}% of the core skills; "
                "this level of coverage supports review but not shortlisting."
            )
        else:
            reasoning.append(
                f"The candidate demonstrates adequate coverage of core skills ({pct}%), "
                "supporting role alignment."
            )

    # ---------------------------
    # Risk interpretation (neural)
    # ---------------------------
    learning_risk = neural_signals.get("learning_curve_risk")
    if learning_risk is not None:
        if learning_risk >= 0.6:
            reasoning.append(
                "The role may involve a higher learning curve, which slightly increased risk considerations."
            )
        elif learning_risk <= 0.3:
            reasoning.append(
                "The candidate demonstrates low learning curve risk for this role."
            )

    # ---------------------------
    # Experience reasoning (relevant-first)
    # ---------------------------
    if jd_min_exp is not None and relevant_exp is not None:
        if relevant_exp < jd_min_exp:
            reasoning.append(
                f"Relevant experience ({relevant_exp} years) falls below the minimum "
                f"requirement of {jd_min_exp} years and was penalized accordingly."
            )
        else:
            reasoning.append(
                f"Relevant experience ({relevant_exp} years) satisfies the minimum "
                f"experience requirement."
            )

    if jd_max_exp is not None and relevant_exp is not None and relevant_exp > jd_max_exp:
        reasoning.append(
            f"The candidate exceeds the upper experience guideline ({jd_max_exp} years); "
            "this was treated as a potential overqualification signal."
        )

    if total_exp is not None and relevant_exp is not None and total_exp > relevant_exp:
        reasoning.append(
            f"Although total experience is {total_exp} years, the evaluation "
            f"prioritized {relevant_exp} years of role-aligned experience."
        )

    # ---------------------------
    # Symbolic rules (translated)
    # ---------------------------
    if symbolic_overrides:
        translated = [RULE_EXPLANATIONS.get(r, r) for r in symbolic_overrides]
        reasoning.append(
            "Rule-based evaluations influenced the outcome, including: "
            + ", ".join(translated) + "."
        )

    # ---------------------------
    # Decision framing
    # ---------------------------
    if decision == "SHORTLIST":
        reasoning.append(
            "Overall signals indicate the candidate is a strong fit for the role."
        )
    elif decision == "REVIEW":
        reasoning.append(
            "The candidate demonstrates partial alignment and warrants human review."
        )
    else:
        reasoning.append(
            "The candidate does not sufficiently meet the role requirements at this stage."
        )

    # ---------------------------
    # Confidence explanation
    # ---------------------------
    if confidence >= 0.8:
        reasoning.append("The system has high confidence in this recommendation.")
    elif confidence >= 0.6:
        reasoning.append(
            "The recommendation is moderately confident and supported by multiple signals."
        )
    else:
        reasoning.append(
            "The recommendation reflects higher uncertainty and benefits from human review."
        )

    # --------------------------------------------------
    # Final explanation object
    # --------------------------------------------------
    explanation = {
        "decision": decision,
        "final_score": final_score,
        "neural_score": neural_score,
        "confidence": confidence,
        "symbolic_adjustments": symbolic_overrides,
        "experience_analysis": {
            "jd_min_experience": jd_min_exp,
            "jd_max_experience": jd_max_exp,
            "total_experience": total_exp,
            "relevant_experience": relevant_exp
        },
        "reasoning_summary": " ".join(reasoning)
    }

    # --------------------------------------------------
    # Persist (NO decision mutation)
    # --------------------------------------------------
    state["final_decision"] = decision
    state["explanation"] = explanation

    end_agent(
        state,
        "Decision Explainer",
        artifacts=explanation,
        start_time=t0
    )

    return state
