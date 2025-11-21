from typing import Dict, Any
from db.VectorDB import VectorDB
from models.LLMModel import LLMModel


class RAGRequestProcessor:
    def __init__(self):
        self.chroma_client = VectorDB()
        self.llm_model = LLMModel()

    def process_query(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """Обработка запроса пользователя"""

        # Поиск релевантных документов
        print("Поиск релевантных документов...")
        search_results = self.chroma_client.search(query, n_results=n_results)

        if not search_results:
            return {
                "response": "Не найдено релевантной информации в базе знаний.",
                "context_used": 0,
                "search_results": []
            }

        # Извлекаем контент из результатов поиска
        context_docs = [result['document'] for result in search_results]

        print(f"Найдено {len(context_docs)} релевантных фрагментов")
        print("Генерация ответа...")

        # Генерация ответа с использованием LLM
        llm_response = self.llm_model.generate_response(query, context_docs)

        return {
            "response": llm_response['response'],
            "context_used": llm_response['context_used'],
            "search_results": search_results,
            "model_info": {
                "model": llm_response.get('model'),
                "prompt_tokens": llm_response.get('prompt_eval_count', 0),
                "completion_tokens": llm_response.get('eval_count', 0)
            }
        }

    def get_system_info(self) -> Dict[str, Any]:
        """Получить информацию о системе"""
        collection_info = self.chroma_client.get_collection_info()

        return {
            "vector_db": {
                "collection": collection_info['name'],
                "documents_count": collection_info['count']
            },
            "llm_model": self.llm_model.model_name
        }