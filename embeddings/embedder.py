import torch
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self):
        self.device = "cpu"
        self.model = SentenceTransformer(
            "./models/all-MiniLM-L6-v2",
            device=self.device
        )

    def encode(self, text):
        with torch.no_grad():
            return self.model.encode(
                text,
                normalize_embeddings=True,
                convert_to_tensor=False
            )
