import os
import glob
import hashlib
import PyPDF2
import docx
from typing import List, Dict, Any
from utils.VectorDB import VectorDB
from utils.VectorStore import VectorStore


class Indexer:
    def __init__(self, data_directory: str):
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
        """Чтение файла с автоматическим определением кодировки"""
        if file_path.endswith('.txt') or file_path.endswith('.md'):
            # Пробуем разные кодировки для русских текстов
            encodings = ['utf-8', 'cp1251', 'koi8-r', 'iso-8859-5', 'windows-1251']

            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read()
                except UnicodeDecodeError:
                    continue

            # Если ни одна кодировка не подошла, используем бинарное чтение с заменой ошибок
            with open(file_path, 'rb') as f:
                return f.read().decode('utf-8', errors='replace')

        elif file_path.endswith('.pdf'):
            return self._read_pdf(file_path)
        elif file_path.endswith('.docx'):
            return self._read_docx(file_path)
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {file_path}")

    def _read_pdf(self, file_path: str) -> str:
        """Чтение PDF файла"""
        try:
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
            doc = docx.Document(file_path)
            return "\n".join([paragraph.text for paragraph in doc.paragraphs])
        except ImportError:
            print("Для чтения DOCX установите python-docx: pip install python-docx")
            return ""

    def _get_file_metadata(self, file_path: str) -> Dict[str, Any]:
        """Получение метаданных файла для проверки изменений"""
        try:
            stat = os.stat(file_path)
            file_size = stat.st_size
            file_mtime = stat.st_mtime

            # Вычисляем хеш файла для точной проверки изменений
            file_hash = self._calculate_file_hash(file_path)

            return {
                'size': file_size,
                'mtime': file_mtime,
                'hash': file_hash,
                'path': file_path
            }
        except Exception as e:
            print(f"Ошибка при получении метаданных файла {file_path}: {e}")
            return {}

    def _calculate_file_hash(self, file_path: str) -> str:
        """Вычисление MD5 хеша файла"""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                # Читаем файл по частям для экономии памяти
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            print(f"Ошибка при вычислении хеша файла {file_path}: {e}")
            return ""

    def _is_file_processed(self, file_path: str, processed_files: Dict[str, Dict[str, Any]]) -> tuple:
        """Проверка, обработан ли файл и не изменился ли он. Возвращает (bool, dict или None)"""
        if file_path not in processed_files:
            return False, None
        
        file_info = processed_files[file_path]
        current_metadata = self._get_file_metadata(file_path)
        
        if not current_metadata:
            return False, None
        
        # Проверяем, изменился ли файл (по хешу - самый надежный способ)
        stored_hash = file_info.get('hash')
        current_hash = current_metadata.get('hash')
        
        if stored_hash and current_hash and stored_hash == current_hash:
            return True, file_info
        
        # Если хеш не сохранен, проверяем по размеру и времени модификации
        stored_size = file_info.get('size')
        stored_mtime = file_info.get('mtime')
        current_size = current_metadata.get('size')
        current_mtime = current_metadata.get('mtime')
        
        if (stored_size == current_size and stored_mtime == current_mtime):
            return True, file_info
        
        return False, file_info

    def _add_single_chunk(self, chunk_content: str, chunk_metadata: Dict, chunk_id: str):
        """Добавление одного чанка в векторную базу"""
        self.chroma_client.add_documents(
            documents=[chunk_content],
            metadatas=[chunk_metadata],
            ids=[chunk_id]
        )

    def _process_document_chunk_by_chunk(self, file_path: str, file_metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Почанковая обработка документа: читаем, обрабатываем и записываем по одному чанку"""
        try:
            # Получаем метаданные файла, если не переданы
            if file_metadata is None:
                file_metadata = self._get_file_metadata(file_path)
            
            # Читаем файл
            content = self._read_file(file_path)
            if not content:
                return {"status": "error", "message": "Файл пуст или не удалось прочитать"}
            
            # Генерируем ID документа
            doc_id = self.vector_store.generate_document_id(content, file_path)
            
            # Используем гибридный чанкер для сохранения древовидной структуры
            chunks_with_metadata = self.vector_store.hybrid_chunk_text(content)
            total_chunks = len(chunks_with_metadata)
            
            chunks_added = 0
            
            # Обрабатываем каждый чанк и сразу добавляем в БД
            for i, chunk_data in enumerate(chunks_with_metadata):
                chunk_id = self.vector_store.generate_chunk_id(doc_id, i)
                chunk_content = chunk_data['content']
                
                chunk_metadata = {
                    'source': file_path,
                    'chunk_index': i,
                    'total_chunks': total_chunks,
                    'original_id': doc_id,
                    # Метаданные для древовидной структуры
                    'level': chunk_data.get('level', 'unknown'),
                    'paragraph_index': chunk_data.get('paragraph_index', -1),
                    'parent_id': chunk_data.get('parent_id'),
                    'sentence_start': chunk_data.get('sentence_start', -1),
                    'sentence_end': chunk_data.get('sentence_end', -1),
                    # Сохраняем метаданные файла для проверки изменений
                    'file_size': file_metadata.get('size', 0),
                    'file_mtime': file_metadata.get('mtime', 0),
                    'file_hash': file_metadata.get('hash', '')
                }
                
                # Добавляем чанк в базу сразу после обработки
                self._add_single_chunk(chunk_content, chunk_metadata, chunk_id)
                chunks_added += 1
            
            return {
                "status": "success",
                "chunks_added": chunks_added,
                "document": file_path,
                "file_metadata": file_metadata
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
                "document": file_path
            }

    def index_documents(self) -> Dict[str, Any]:
        """Основной метод индексации документов (оптимизирован для больших файлов с проверкой изменений)"""
        print("Поиск документов...")
        supported_extensions = ['*.txt', '*.md', '*.pdf', '*.docx']
        all_files = []
        
        for extension in supported_extensions:
            file_pattern = os.path.join(self.data_directory, f"**/{extension}")
            files = glob.glob(file_pattern, recursive=True)
            all_files.extend(files)
        
        if not all_files:
            return {"status": "error", "message": "Документы не найдены"}
        
        print(f"Найдено {len(all_files)} документов")
        
        # Получаем информацию об уже обработанных файлах
        print("Проверка уже обработанных файлов...")
        processed_files = self.chroma_client.get_processed_files_info()
        print(f"Найдено {len(processed_files)} уже обработанных файлов в базе")
        
        print("Обработка документов почанково...")
        
        total_chunks = 0
        processed_docs = 0
        skipped_docs = 0
        updated_docs = 0
        errors = []
        
        # Обрабатываем каждый файл по отдельности
        for file_path in all_files:
            # Проверяем, обработан ли файл и не изменился ли он
            is_processed, file_info = self._is_file_processed(file_path, processed_files)
            
            if is_processed:
                print(f"Пропуск (не изменился): {file_path}")
                skipped_docs += 1
                continue
            
            # Если файл изменился, удаляем старые чанки
            if file_info:
                print(f"Файл изменился, удаление старых чанков: {file_path}")
                deleted_count = self.chroma_client.delete_documents_by_source(file_path)
                print(f"  Удалено старых чанков: {deleted_count}")
                updated_docs += 1
            
            # Получаем метаданные файла перед обработкой
            file_metadata = self._get_file_metadata(file_path)
            
            is_new_file = not file_info  # Новый файл, если его нет в обработанных
            status_text = "Обновление" if file_info else "Обработка"
            print(f"{status_text}: {file_path}")
            
            result = self._process_document_chunk_by_chunk(file_path, file_metadata)
            
            if result["status"] == "success":
                if is_new_file:
                    processed_docs += 1
                total_chunks += result["chunks_added"]
                print(f"  ✓ Добавлено чанков: {result['chunks_added']}")
            else:
                errors.append({"file": file_path, "error": result.get("message", "Unknown error")})
                print(f"  ✗ Ошибка: {result.get('message', 'Unknown error')}")
        
        print(f"\nДобавление в векторную базу завершено")
        print(f"  Новых файлов: {processed_docs}")
        print(f"  Обновленных файлов: {updated_docs}")
        print(f"  Пропущено (без изменений): {skipped_docs}")
        
        return {
            "status": "success",
            "documents_processed": processed_docs,
            "documents_updated": updated_docs,
            "documents_skipped": skipped_docs,
            "chunks_created": total_chunks,
            "errors": errors if errors else None,
            "collection_info": self.chroma_client.get_collection_info()
        }

    def add_single_document(self, file_path: str) -> Dict[str, Any]:
        """Добавление одного документа в индекс (использует почанковую обработку)"""
        return self._process_document_chunk_by_chunk(file_path)