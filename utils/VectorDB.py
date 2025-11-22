import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any


class VectorDB:
    def __init__(self, persist_directory: str = "./db/chroma_db"):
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

    def get_processed_files_info(self, collection_name: str = "documents") -> Dict[str, Dict[str, Any]]:
        """Получить информацию о всех обработанных файлах из метаданных"""
        try:
            collection = self.get_or_create_collection(collection_name)
            # Получаем все документы из коллекции
            all_data = collection.get(include=['metadatas'])
            
            processed_files = {}
            
            if all_data and all_data.get('metadatas'):
                for metadata in all_data['metadatas']:
                    source = metadata.get('source')
                    if source:
                        original_id = metadata.get('original_id', '')
                        
                        # Сохраняем информацию о файле
                        if source not in processed_files:
                            processed_files[source] = {
                                'original_id': original_id,
                                'chunks_count': 0,
                                'last_seen_chunk_index': -1,
                                'hash': metadata.get('file_hash', ''),
                                'size': metadata.get('file_size', 0),
                                'mtime': metadata.get('file_mtime', 0)
                            }
                        else:
                            # Обновляем метаданные файла (берем из любого чанка)
                            if not processed_files[source].get('hash') and metadata.get('file_hash'):
                                processed_files[source]['hash'] = metadata.get('file_hash', '')
                            if not processed_files[source].get('size') and metadata.get('file_size'):
                                processed_files[source]['size'] = metadata.get('file_size', 0)
                            if not processed_files[source].get('mtime') and metadata.get('file_mtime'):
                                processed_files[source]['mtime'] = metadata.get('file_mtime', 0)
                        
                        # Обновляем количество чанков
                        chunk_index = metadata.get('chunk_index', 0)
                        processed_files[source]['chunks_count'] = max(
                            processed_files[source]['chunks_count'],
                            chunk_index + 1
                        )
                        processed_files[source]['last_seen_chunk_index'] = max(
                            processed_files[source]['last_seen_chunk_index'],
                            chunk_index
                        )
            
            return processed_files
        except Exception as e:
            # Если коллекция пуста или не существует, возвращаем пустой словарь
            return {}

    def delete_documents_by_source(self, source: str, collection_name: str = "documents"):
        """Удалить все документы (чанки) связанные с конкретным файлом"""
        try:
            collection = self.get_or_create_collection(collection_name)
            # Получаем все ID документов для данного источника
            all_data = collection.get(include=['metadatas', 'ids'])
            
            if all_data and all_data.get('metadatas') and all_data.get('ids'):
                ids_to_delete = []
                for i, metadata in enumerate(all_data['metadatas']):
                    if metadata.get('source') == source:
                        ids_to_delete.append(all_data['ids'][i])
                
                if ids_to_delete:
                    collection.delete(ids=ids_to_delete)
                    return len(ids_to_delete)
            return 0
        except Exception as e:
            print(f"Ошибка при удалении документов для {source}: {e}")
            return 0