from sentence_transformers import SentenceTransformer
import hashlib
from typing import List, Dict


class VectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(model_name)
        self.chunk_size = 1024
        self.chunk_overlap = 200

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Генерация эмбеддингов для текстов"""
        return self.embedding_model.encode(texts).tolist()

    def chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        """Разбивка текста на чанки с перекрытием"""
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)

            if end >= len(text):
                break

            start = end - chunk_overlap

        return chunks

    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        """Обработка документов: чанкование и создание эмбеддингов"""
        processed_chunks = []

        for doc in documents:
            chunks = self.chunk_text(doc['content'])

            for i, chunk in enumerate(chunks):
                chunk_id = hashlib.md5(f"{doc['id']}_{i}".encode()).hexdigest()

                processed_chunks.append({
                    'id': chunk_id,
                    'content': chunk,
                    'embedding': self.generate_embeddings([chunk])[0],
                    'metadata': {
                        'source': doc.get('source', 'unknown'),
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'original_id': doc['id']
                    }
                })

        return processed_chunks

    def generate_document_id(self, content: str, source: str) -> str:
        """Генерация уникального ID для документа"""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{source}_{content_hash[:8]}"