We are building an Explainable, Neuro-Symbolic, Agentic CV Screening Engine

Core Idea:
     Neural models propose → Symbolic layer corrects → System explains

This mirrors human hiring reasoning.

Uses all Open Source tech stack

| Component     | Technology                        |
| ------------- | --------------------------------- |
| LLM           | **Ollama** (LLaMA 3 / Mistral)    |
| Embeddings    | `sentence-transformers`           |
| Multi-Agent   | **LangGraph**                     |
| NSAI          | Rule engine + symbolic correction |
| Vector Search | FAISS                             |
| UI            | Streamlit                         |
| Parsing       | PyMuPDF / docx                    |
| Config        | YAML                              |
| OS            | Windows / macOS                   |

Advantages of Local LLM (running at http://localhost:11434/)
a. Local LLM (no OpenAI / no API cost)
b. Works with LangChain / LlamaIndex / CrewAI
c. Perfect for Responsible AI, privacy-safe demos
d. Ideal for agent orchestration + tools