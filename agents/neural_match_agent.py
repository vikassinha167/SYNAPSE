from embeddings.embedder import Embedder
from sklearn.metrics.pairwise import cosine_similarity
from utils.agent_utils import start_agent, end_agent
from utils.ollama_client import call_llm
from utils.json_utils import safe_json_loads

embedder = Embedder()

# -----------------------------
# Utilities
# -----------------------------
def safe_text(x):
    if isinstance(x, dict):
        return " ".join(map(str, x.values()))
    if isinstance(x, list):
        return " ".join(map(str, x))
    return str(x)

def bounded(x):
    return float(max(0.0, min(1.0, x)))

def calibrate_llm_score(x):
    if x < 0.4:
        return x
    return bounded(0.6 + (x - 0.4) * 0.8)

def build_resume_skill_text(skills: dict) -> str:
    chunks = []
    for skill, meta in skills.items():
        years = meta.get("years")
        contexts = meta.get("contexts", [])
        ctx = ", ".join(contexts)

        if years and ctx:
            chunks.append(f"{skill} used for {years} years in {ctx}")
        elif ctx:
            chunks.append(f"{skill} used in {ctx}")
        else:
            chunks.append(skill)

    return " ".join(chunks)

def build_role_text(roles):
    return " ".join(
        f"{r.get('title','')} for {r.get('years','')} years"
        for r in roles if isinstance(r, dict)
    )

# -----------------------------
# LLM Inference
# -----------------------------
def infer_human_alignment(jd_text, resume_text):
    prompt = f"""
    You are a senior technical recruiter.

    Return STRICT JSON:
    {{
      "intent_alignment": number (0–1),
      "latent_capability": number (0–1),
      "transferability": number (0–1),
      "learning_curve_risk": number (0–1),
      "rationale": string (max 1 sentence)
    }}

    JD:
    {jd_text[:2500]}

    Resume:
    {resume_text[:2500]}
    """

    response = call_llm(prompt)
    return safe_json_loads(
        response,
        fallback={
            "intent_alignment": 0.6,
            "latent_capability": 0.6,
            "transferability": 0.6,
            "learning_curve_risk": 0.3,
            "rationale": "Fallback: partial alignment inferred."
        }
    )

# -----------------------------
# Main Agent
# -----------------------------
def run(state):
    t0 = start_agent(state, "Neural Similarity Agent")

    jd = state["jd_structured"]
    resume = state["resume_structured"]
    controls = state.get("controls", {})

    match_strictness = controls.get("match_strictness", 0.5)
    risk_tolerance = controls.get("risk_tolerance", 0.6)

    # =============================
    # 1. Semantic Similarities
    # =============================
    jd_core = " ".join(jd.get("core_skills", []))
    jd_secondary = " ".join(jd.get("secondary_skills", []))

    resume_skill_text = build_resume_skill_text(resume.get("skills", {}))

    jd_resp = " ".join([
        *jd.get("responsibilities", []),
        *jd.get("secondary_skills", [])
    ])

    resume_evidence = " ".join([
        *resume.get("projects", []),
        *resume.get("claims", []),
        resume_skill_text
    ])

    role_text = build_role_text(resume.get("roles", []))

    core_skill_sim = cosine_similarity(
        [embedder.encode(jd_core)],
        [embedder.encode(resume_skill_text)]
    )[0][0] if jd_core and resume_skill_text else 0.0

    secondary_skill_sim = cosine_similarity(
        [embedder.encode(jd_secondary)],
        [embedder.encode(resume_skill_text)]
    )[0][0] if jd_secondary and resume_skill_text else 0.0


    skill_sim = 0.75 * core_skill_sim + 0.25 * secondary_skill_sim
    core_skill_coverage = min(1.0, skill_sim / 0.75)

    evidence_sim = cosine_similarity(
        [embedder.encode(jd_resp)],
        [embedder.encode(resume_evidence)]
    )[0][0] if jd_resp and resume_evidence else 0.0

    role_sim = cosine_similarity(
        [embedder.encode(jd.get("job_title", ""))],
        [embedder.encode(role_text)]
    )[0][0] if role_text else 0.0

    # =============================
    # 2. Human Alignment
    # =============================
    if skill_sim >= 0.6 and evidence_sim >= 0.5:
        intent_alignment = 0.85
        latent_capability = 0.85
        transferability = 0.8
        learning_risk = 0.2
        rationale = "Strong semantic and evidence alignment detected."
    else:
        alignment = infer_human_alignment(
            safe_text(jd),
            safe_text(resume)
        )

        intent_alignment = calibrate_llm_score(bounded(alignment["intent_alignment"]))
        latent_capability = calibrate_llm_score(bounded(alignment["latent_capability"]))
        transferability = calibrate_llm_score(bounded(alignment["transferability"]))
        learning_risk = bounded(alignment["learning_curve_risk"])
        rationale = alignment.get("rationale", "")

    # =============================
    # 3. Match Score
    # =============================
    semantic_weight = 0.3 + 0.5 * match_strictness
    human_weight = 1.0 - semantic_weight

    match_score = (
        semantic_weight * (
            0.6 * skill_sim +
            0.3 * evidence_sim +
            0.1 * role_sim
        ) +
        human_weight * (
            0.6 * intent_alignment +
            0.4 * latent_capability
        )
    )
    match_score = bounded(match_score)

    # =============================
    # 4. Risk (ADVISORY, CONTROLLED)
    # =============================
    risk_score = bounded(
        (1 - transferability) * 0.6 +
        learning_risk * 0.4
    )

    effective_risk = risk_score * (1 - risk_tolerance)

    human_protected = (
        intent_alignment >= 0.85 and
        latent_capability >= 0.85
    )

    if human_protected:
        effective_risk *= 0.5

    risk_impact = 0.25 * (1 - match_strictness)

    final_score = match_score * (1 - risk_impact * effective_risk)
    final_score = bounded(final_score)

    if human_protected:
        final_score = max(final_score, 0.70)

    # ---------------------------------
    # Adjacent role clamp (non-core profiles)
    # ---------------------------------
    if core_skill_coverage < 0.15 and match_strictness >= 0.25:
        final_score = min(final_score, 0.49)

    # =============================
    # 6. Persist State
    # =============================
    state["neural_score"] = final_score
    state["core_skill_coverage"] = round(core_skill_coverage, 2)
    state["neural_signals"] = {
        "skill_similarity": bounded(skill_sim),
        "evidence_similarity": bounded(evidence_sim),
        "role_similarity": bounded(role_sim),
        "intent_alignment": intent_alignment,
        "latent_capability": latent_capability,
        "transferability": transferability,
        "learning_curve_risk": learning_risk,
        "risk_score": risk_score,
        "effective_risk": effective_risk,
        "match_score": match_score
    }

    end_agent(
        state,
        "Neural Similarity Agent",
        artifacts={
            "neural_score": final_score,
            "signals": state["neural_signals"],
            "rationale": rationale
        },
        start_time=t0
    )

    return state
