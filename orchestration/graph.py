from langgraph.graph import StateGraph
from agents import (
    jd_agent,
    resume_agent,
    neural_match_agent,
    symbolic_reasoner_agent,
    bias_guard_agent,
    explanation_agent
)

graph = StateGraph(dict)

graph.add_node("jd", jd_agent.run)
graph.add_node("resume", resume_agent.run)
graph.add_node("neural", neural_match_agent.run)
graph.add_node("symbolic", symbolic_reasoner_agent.run)
graph.add_node("bias", bias_guard_agent.run)
graph.add_node("explain", explanation_agent.run)

graph.set_entry_point("jd")
graph.add_edge("jd", "resume")
graph.add_edge("resume", "neural")
graph.add_edge("neural", "symbolic")
graph.add_edge("symbolic", "bias")
graph.add_edge("bias", "explain")

app = graph.compile()
