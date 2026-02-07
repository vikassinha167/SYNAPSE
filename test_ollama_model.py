import ollama

response = ollama.chat(
    model="llama3",
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Explain agentic AI in one paragraph."}
    ]
)

print(response["message"]["content"])


