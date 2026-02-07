import time

def start_agent(state, agent_name):
    start = time.time()
    state.setdefault("agent_stages", [])
    return start

def end_agent(state, agent_name, artifacts=None, status="completed", start_time=None):
    duration = None
    if start_time:
        duration = int((time.time() - start_time) * 1000)

    state["agent_stages"].append({
        "agent": agent_name,
        "status": status,
        "artifacts": artifacts or {},
        "time_ms": duration
    })
