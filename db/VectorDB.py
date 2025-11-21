import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any


class VectorDB:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

    def get_or_create_collection(self, collection_name: str = "documents"):
        """Получить или создать коллекцию в ChromaDB"""
        try:
            collection = self.client.get_collection(collection_name)
        except Exception:
            collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Document storage for RAG system"}
            )
        return collection

    def add_documents(self, documents: List[str], metadatas: List[Dict], ids: List[str],
                      collection_name: str = "documents"):
        """Добавить документы в коллекцию"""
        collection = self.get_or_create_collection(collection_name)
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query: str, n_results: int = 5, collection_name: str = "documents") -> List[Dict[str, Any]]:
        """Поиск похожих документов"""
        collection = self.get_or_create_collection(collection_name)
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )

        formatted_results = []
        if results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'document': doc,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else 0,
                    'id': results['ids'][0][i] if results['ids'] else ''
                })

        return formatted_results

    def get_collection_info(self, collection_name: str = "documents") -> Dict:
        """Получить информацию о коллекции"""
        collection = self.get_or_create_collection(collection_name)
        return {
            "name": collection_name,
            "count": collection.count()
        }