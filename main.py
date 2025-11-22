from core.indexing.Indexer import Indexer
from core.request.RAGRequestProcessor import RAGRequestProcessor
import os


class RAGSystem:
    def __init__(self, data_directory: str = "./store", auto_initialize: bool = True):
        self.data_directory = data_directory
        self.indexer = Indexer(data_directory)
        self.processor = RAGRequestProcessor()

        # Создаем директорию для данных если не существует
        os.makedirs(data_directory, exist_ok=True)
        
        # Автоматическая инициализация системы при запуске
        if auto_initialize:
            self.initialize_system()

    def initialize_system(self):
        """Инициализация системы - индексация документов с проверкой изменений"""
        print("=== Инициализация RAG системы ===")
        result = self.indexer.index_documents()
        print(f"Статус: {result['status']}")
        if result['status'] == 'success':
            print(f"Новых/обновленных документов: {result['documents_processed'] + result.get('documents_updated', 0)}")
            print(f"Пропущено (без изменений): {result.get('documents_skipped', 0)}")
            print(f"Создано чанков: {result['chunks_created']}")
        return result

    def add_document(self, file_path: str):
        """Добавление нового документа"""
        if not os.path.exists(file_path):
            return {"status": "error", "message": "Файл не существует"}

        result = self.indexer.add_single_document(file_path)
        return result

    def ask_question(self, question: str, n_results: int = 5):
        """Задать вопрос системе"""
        return self.processor.process_query(question, n_results=n_results)

    def get_system_info(self):
        """Получить информацию о системе"""
        return self.processor.get_system_info()


# Пример использования
if __name__ == "__main__":
    import sys
    
    # Проверяем аргументы командной строки
    if len(sys.argv) > 1 and sys.argv[1] == "--ui":
        # Запуск веб-интерфейса
        import subprocess
        import os
        
        ui_path = os.path.join(os.path.dirname(__file__), "UI", "app.py")
        
        if os.path.exists(ui_path):
            print("Запуск веб-интерфейса...")
            print("Откройте браузер по адресу: http://localhost:8501")
            subprocess.run(["streamlit", "run", ui_path])
        else:
            print(f"Ошибка: файл {ui_path} не найден")
    else:
        # Запуск в консольном режиме (для совместимости)
        print("Для запуска веб-интерфейса используйте: python main.py --ui")
        print("\nИли напрямую: streamlit run UI/app.py")
        print("\n" + "="*50)
        
        # Инициализация системы (автоматически вызывается при создании объекта)
        rag_system = RAGSystem()

        # Если нужно отключить автоматическую инициализацию:
        # rag_system = RAGSystem(auto_initialize=False)
        # rag_system.initialize_system()  # Ручной вызов

        # Добавление нового документа
        # rag_system.add_document("./store/russian_news.txt")

        # Задать вопрос
        question = "В какой статье говориться о том, кто должен заботиться о нетрудоспособных родителях?"
        response = rag_system.ask_question(question)

        print(f"Вопрос: {question}")
        print(f"Ответ: {response['response']}")
        print(f"Использовано контекстов: {response['context_used']}")