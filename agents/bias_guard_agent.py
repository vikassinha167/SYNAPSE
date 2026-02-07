import re
from utils.agent_utils import start_agent, end_agent
from nsai.symbolic_engine import load_rules


def _mask_bias_terms(text: str, forbidden_terms: list[str]) -> tuple[str, list[str]]:
    """
    Masks forbidden bias-related terms from free text.
    Returns sanitized text and list of detected terms.
    """
    detected = []
    sanitized_text = text

    for term in forbidden_terms:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        if pattern.search(sanitized_text):
            detected.append(term)
            sanitized_text = pattern.sub("[REDACTED]", sanitized_text)

    return sanitized_text, detected


def run(state: dict) -> dict:
    """
    Bias Guard Agent
    ----------------
    Enforces fairness-by-design by removing or masking all forbidden
    demographic and protected attributes defined in rules.yaml.
    """

    t0 = start_agent(state, "Bias Guard")

    # Load bias policy from rules.yaml
    rules = load_rules()
    forbidden_fields = rules.get("bias_protection", {}).get("forbidden_fields", [])

    removed_structured_fields = []
    masked_text_fields = {}
    detected_bias_terms = set()

    # Remove forbidden structured fields
    for field in forbidden_fields:
        if field in state:
            removed_structured_fields.append(field)
            state.pop(field, None)

    # Mask forbidden terms from free-text fields
    text_fields = ["resume_text", "parsed_resume_text"]

    for field in text_fields:
        if field in state and isinstance(state[field], str):
            sanitized_text, detected = _mask_bias_terms(
                state[field],
                forbidden_fields
            )
            state[field] = sanitized_text
            if detected:
                masked_text_fields[field] = detected
                detected_bias_terms.update(detected)

    # Final bias assessment
    bias_status = "PASSED"
    if removed_structured_fields or detected_bias_terms:
        bias_status = "ENFORCED"

    # Attach auditable artifacts
    state["bias_guard"] = {
        "status": bias_status,
        "removed_structured_fields": removed_structured_fields,
        "masked_text_fields": masked_text_fields,
        "forbidden_fields_policy": forbidden_fields,
    }

    end_agent(
        state,
        "Bias Guard",
        artifacts={
            "bias_status": bias_status,
            "removed_structured_fields": removed_structured_fields,
            "masked_text_fields": masked_text_fields,
            "policy_source": "rules.yaml"
        },
        start_time=t0
    )

    return state
