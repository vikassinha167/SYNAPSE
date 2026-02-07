from utils.ollama_client import call_llm
from utils.agent_utils import start_agent, end_agent
from utils.json_utils import safe_json_loads

def run(state):
    t0 = start_agent(state, "JD Parser")

    prompt = f"""
    You are an information extraction system.

    Return STRICT JSON with this schema:
    {{
    "core_skills": [string],
    "secondary_skills": [string],
    "min_years_experience": number,
    "max_years_experience" :number,
    "responsibilities": [string]
    }}

    Job Description:
    {state['jd_text']}
    """


    response = call_llm(prompt)
    jd_structured = safe_json_loads(
        response,
        fallback={
            "core_skills": [],
            "min_years_experience": 0
        }
    )

    state["jd_structured"] = jd_structured

    end_agent(
        state,
        "JD Parser",
        artifacts=jd_structured,
        start_time=t0
    )
    return state
