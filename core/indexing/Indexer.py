import os
import glob
from typing import List, Dict, Any
from db.VectorDB import VectorDB
from store.VectorStore import VectorStore


class Indexer:
    def __init__(self, data_directory: str = "./data"):
        self.data_directory = data_directory
        self.vector_store = VectorStore()
        self.chroma_client = VectorDB()

    def load_documents_from_directory(self) -> List[Dict]:
        """Загрузка документов из директории"""
        documents = []
        supported_extensions = ['*.txt', '*.md', '*.pdf', '*.docx']

        for extension in supported_extensions:
            file_pattern = os.path.join(self.data_directory, f"**/{extension}")
            files = glob.glob(file_pattern, recursive=True)

            for file_path in files:
                try:
                    content = self._read_file(file_path)
                    doc_id = self.vector_store.generate_document_id(content, file_path)

                    documents.append({
                        'id': doc_id,
                        'content': content,
                        'source': file_path,
                        'file_type': extension.replace('*.', '')
                    })

                except Exception as e:
                    print(f"Ошибка при чтении файла {file_path}: {e}")

        return documents

    def _read_file(self, file_path: str) -> str:
        """Чтение файла в зависимости от типа"""
        if file_path.endswith('.txt') or file_path.endswith('.md'):
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif file_path.endswith('.pdf'):
            return self._read_pdf(file_path)
        elif file_path.endswith('.docx'):
            return self._read_docx(file_path)
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {file_path}")

    def _read_pdf(self, file_path: str) -> str:
        """Чтение PDF файла"""
        try:
            import PyPDF2
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()
                return text
        except ImportError:
            print("Для чтения PDF установите PyPDF2: pip install PyPDF2")
            return ""

    def _read_docx(self, file_path: str) -> str:
        """Чтение DOCX файла"""
        try:
            import docx
            doc = docx.Document(file_path)
            return "\n".join([paragraph.text for paragraph in doc.paragraphs])
        except ImportError:
            print("Для чтения DOCX установите python-docx: pip install python-docx")
            return ""

    def index_documents(self) -> Dict[str, Any]:
        """Основной метод индексации документов"""
        print("Загрузка документов...")
        documents = self.load_documents_from_directory()

        if not documents:
            return {"status": "error", "message": "Документы не найдены"}

        print(f"Найдено {len(documents)} документов")
        print("Обработка документов...")

        processed_chunks = self.vector_store.process_documents(documents)

        print(f"Создано {len(processed_chunks)} чанков")
        print("Добавление в векторную базу...")

        # Добавляем чанки в ChromaDB
        for chunk in processed_chunks:
            self.chroma_client.add_documents(
                documents=[chunk['content']],
                metadatas=[chunk['metadata']],
                ids=[chunk['id']]
            )

        return {
            "status": "success",
            "documents_processed": len(documents),
            "chunks_created": len(processed_chunks),
            "collection_info": self.chroma_client.get_collection_info()
        }

    def add_single_document(self, file_path: str) -> Dict[str, Any]:
        """Добавление одного документа в индекс"""
        try:
            content = self._read_file(file_path)
            doc_id = self.vector_store.generate_document_id(content, file_path)

            document = {
                'id': doc_id,
                'content': content,
                'source': file_path,
                'file_type': os.path.splitext(file_path)[1]
            }

            processed_chunks = self.vector_store.process_documents([document])

            for chunk in processed_chunks:
                self.chroma_client.add_documents(
                    documents=[chunk['content']],
                    metadatas=[chunk['metadata']],
                    ids=[chunk['id']]
                )

            return {
                "status": "success",
                "chunks_added": len(processed_chunks),
                "document": file_path
            }

        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }