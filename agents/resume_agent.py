from utils.ollama_client import call_llm
from utils.agent_utils import start_agent, end_agent
from utils.json_utils import safe_json_loads

def run(state):
    t0 = start_agent(state, "Resume Parser")

    prompt = f"""
    You are an information extraction system.

    Return STRICT JSON with this schema:
    {{
    "skills": {{
        "<skill_name>": {{
        "years": number,
        "contexts": [string]
        }}
    }},
    "total_years_experience": number,
    "relevant_years_experience": number,
    "roles": [
        {{
        "title": string,
        "years": number
        }}
    ],
    "projects": [string],
    "claims": [string]
    }}

    Resume:
    {state['resume_text']}
    """
    

    response = call_llm(prompt)
    resume_structured = safe_json_loads(
        response,
        fallback={
            "skills": [],
            "total_years_experience": 0,
            "relevant_years_experience":0,
            "roles": [],
            "projects": [],
            "claims": []
        }
    )

    state["resume_structured"] = resume_structured

    end_agent(
        state,
        "Resume Parser",
        artifacts=resume_structured,
        start_time=t0
    )
    return state
