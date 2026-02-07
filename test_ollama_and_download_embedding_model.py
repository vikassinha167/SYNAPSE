# import ollama

# response = ollama.chat(
#     model="llama3",
#     messages=[
#         {"role": "system", "content": "You are a helpful AI assistant."},
#         {"role": "user", "content": "Explain agentic AI in one paragraph."}
#     ]
# )

# print(response["message"]["content"])


# LOAD SENTENCE TRANSFORMER MODEL LOCALLY FOR OFFLINE USAGE
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer(
#     "sentence-transformers/all-MiniLM-L6-v2",
#     device="cpu"
# )

# model.save("./models/all-MiniLM-L6-v2")
# print("Model saved successfully")


## Command to change environment
# python3 -m venv venv
# source venv/bin/activate
# pip install -r requirements.txt

# Command to run the application 
# streamlit run app/streamlit_app.py

# from sentence_transformers import SentenceTransformer
# m = SentenceTransformer("./models/all-MiniLM-L6-v2")
# print(m)
