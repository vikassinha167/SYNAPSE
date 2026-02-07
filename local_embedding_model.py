# LOAD SENTENCE TRANSFORMER MODEL LOCALLY FOR OFFLINE USAGE
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
     "sentence-transformers/all-MiniLM-L6-v2",
     device="cpu"
 )

model.save("./models/all-MiniLM-L6-v2")
print("Model saved successfully")

# Test the locally created model
# from sentence_transformers import SentenceTransformer
# m = SentenceTransformer("./models/all-MiniLM-L6-v2")
# print(m)