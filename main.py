from core.indexing import Indexer
from core.request import RAGRequestProcessor
import os


class RAGSystem:
    def __init__(self, data_directory: str = "./data"):
        self.data_directory = data_directory
        self.indexer = Indexer(data_directory)
        self.processor = RAGRequestProcessor()

        # Создаем директорию для данных если не существует
        os.makedirs(data_directory, exist_ok=True)

    def initialize_system(self):
        """Инициализация системы - индексация документов"""
        print("=== Инициализация RAG системы ===")
        result = self.indexer.index_documents()
        print(f"Статус: {result['status']}")
        if result['status'] == 'success':
            print(f"Обработано документов: {result['documents_processed']}")
            print(f"Создано чанков: {result['chunks_created']}")
        return result

    def add_document(self, file_path: str):
        """Добавление нового документа"""
        if not os.path.exists(file_path):
            return {"status": "error", "message": "Файл не существует"}

        result = self.indexer.add_single_document(file_path)
        return result

    def ask_question(self, question: str):
        """Задать вопрос системе"""
        return self.processor.process_query(question)

    def get_system_info(self):
        """Получить информацию о системе"""
        return self.processor.get_system_info()


# Пример использования
if __name__ == "__main__":
    # Инициализация системы
    rag_system = RAGSystem()

    # Индексация документов (выполняется один раз)
    rag_system.initialize_system()

    # Добавление нового документа
    rag_system.add_document("./russian_news.txt")

    # Задать вопрос
    question = "25 марта пять депутат от крупный французский оппозиционный партия республиканец прибывали где?"
    response = rag_system.ask_question(question)

    print(f"Вопрос: {question}")
    print(f"Ответ: {response['response']}")
    print(f"Использовано контекстов: {response['context_used']}")