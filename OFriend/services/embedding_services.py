from config import Config
from utils import logger
import requests
import numpy as np


class EmbeddingService:
    def __init__(self):
        self.embedding_params = Config().params["embedding"]
        logger.log_action(
            "EmbeddingService.__init__", "INFO", "EmbeddingService initialized."
        )

    def get_embedding(self, text):
        url = f"{self.embedding_params['base_url']}/api/embeddings"

        try:
            logger.log_action(
                "EmbeddingService.get_embedding",
                "INFO",
                f"request embedding for text: {text}",
            )
            response = requests.post(url, json={"sentences": text})
            if response.status_code == 200:
                return response.json()["embeddings"][0]

        except Exception as e:
            logger.log_action(
                "EmbeddingService.get_embedding",
                "ERROR",
                f"request embedding failed: {e}",
            )
            return None
