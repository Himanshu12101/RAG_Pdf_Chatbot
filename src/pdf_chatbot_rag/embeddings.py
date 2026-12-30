import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Any,Tuple,Dict,List

class EmbeddingManager:
    # handles embedding generation using sentence transformer
    def __init__(self,model_name:str="all-MiniLM-L6-V2"):
        self.model_name=model_name
        self.model=None
        self._load_model()

    def _load_model(self):
        # load the sentence-transformer model
        try:
            self.model=SentenceTransformer(self.model_name)
        except Exception as e:
            print(f"Error loading model {self.model_name} : {e}")
            raise

    def generate_embedding(self,texts:List[str])->np.ndarray:
        # generate embedding for a list of text
        if not self.model:
            raise ValueError("Model not loaded")
        embeddings=self.model.encode(texts)
        return embeddings
