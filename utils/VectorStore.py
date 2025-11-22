from sentence_transformers import SentenceTransformer
import hashlib
import re
from typing import List, Dict, Tuple, Optional, Any


class VectorStore:
    def __init__(self, model_name: str = "./models/all-MiniLM-L6-v2"):
        # если модели нет локально str = "sentence-transformers/all-MiniLM-L6-v2"
        self.embedding_model = SentenceTransformer(model_name)
        self.chunk_size = 1024
        self.chunk_overlap = 200

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Генерация эмбеддингов для текстов"""
        return self.embedding_model.encode(texts).tolist()

    def _split_by_paragraphs(self, text: str) -> List[str]:
        """Разбивка текста на абзацы"""
        # Разбиваем по двойным переносам строк или более
        paragraphs = re.split(r'\n\s*\n+', text.strip())
        return [p.strip() for p in paragraphs if p.strip()]

    def _split_by_sentences(self, text: str) -> List[str]:
        """Разбивка текста на предложения"""
        # Улучшенное разбиение с учетом различных случаев
        # Паттерн: точка/вопросительный/восклицательный знак + пробел или перенос строки
        sentence_endings = re.compile(r'([.!?]+)\s+')
        sentences = []
        last_end = 0
        
        for match in sentence_endings.finditer(text):
            # Извлекаем предложение включая знак препинания
            sentence = text[last_end:match.end()].strip()
            if sentence:
                sentences.append(sentence)
            last_end = match.end()
        
        # Добавляем остаток текста, если есть
        if last_end < len(text):
            remainder = text[last_end:].strip()
            if remainder:
                sentences.append(remainder)
        
        # Если не нашли предложений, возвращаем весь текст как одно предложение
        if not sentences:
            sentences = [text.strip()] if text.strip() else []
        
        return sentences

    def _merge_small_chunks(self, chunks: List[str], min_chunk_size: int = 100) -> List[str]:
        """Объединение слишком маленьких чанков с соседними"""
        if not chunks:
            return []
        
        merged = []
        current = chunks[0]
        
        for i in range(1, len(chunks)):
            if len(current) < min_chunk_size and len(current) + len(chunks[i]) <= self.chunk_size * 1.5:
                current += " " + chunks[i]
            else:
                merged.append(current)
                current = chunks[i]
        
        merged.append(current)
        return merged

    def hybrid_chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[Dict[str, Any]]:
        """
        Гибридный чанкер с сохранением древовидной структуры.
        Возвращает список словарей с чанками и их метаданными.
        """
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap
        
        # Шаг 1: Разбиваем на абзацы (первый уровень иерархии)
        paragraphs = self._split_by_paragraphs(text)
        
        chunks_with_metadata = []
        
        for para_idx, paragraph in enumerate(paragraphs):
            # Если абзац маленький, добавляем его как отдельный чанк
            if len(paragraph) <= chunk_size:
                chunks_with_metadata.append({
                    'content': paragraph,
                    'level': 'paragraph',
                    'paragraph_index': para_idx,
                    'parent_id': None,
                    'sentence_start': 0,
                    'sentence_end': 0
                })
                continue
            
            # Если абзац большой, разбиваем на предложения (второй уровень)
            sentences = self._split_by_sentences(paragraph)
            
            # Группируем предложения в чанки
            current_chunk = []
            current_length = 0
            sentence_start_idx = 0
            
            for sent_idx, sentence in enumerate(sentences):
                sent_length = len(sentence)
                
                # Если добавление предложения не превышает размер чанка
                if current_length + sent_length <= chunk_size:
                    current_chunk.append(sentence)
                    current_length += sent_length + 1  # +1 за пробел
                else:
                    # Сохраняем текущий чанк
                    if current_chunk:
                        chunk_content = " ".join(current_chunk)
                        chunks_with_metadata.append({
                            'content': chunk_content,
                            'level': 'sentence_group',
                            'paragraph_index': para_idx,
                            'parent_id': f"para_{para_idx}",
                            'sentence_start': sentence_start_idx,
                            'sentence_end': sent_idx - 1
                        })
                    
                    # Начинаем новый чанк с перекрытием
                    overlap_sentences = []
                    overlap_length = 0
                    
                    # Добавляем перекрытие из предыдущего чанка
                    for i in range(len(current_chunk) - 1, -1, -1):
                        sent = current_chunk[i]
                        if overlap_length + len(sent) <= chunk_overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_length += len(sent) + 1
                        else:
                            break
                    
                    current_chunk = overlap_sentences + [sentence]
                    current_length = sum(len(s) for s in current_chunk) + len(current_chunk) - 1
                    sentence_start_idx = sent_idx - len(overlap_sentences)
            
            # Добавляем последний чанк из абзаца
            if current_chunk:
                chunk_content = " ".join(current_chunk)
                chunks_with_metadata.append({
                    'content': chunk_content,
                    'level': 'sentence_group',
                    'paragraph_index': para_idx,
                    'parent_id': f"para_{para_idx}",
                    'sentence_start': sentence_start_idx,
                    'sentence_end': len(sentences) - 1
                })
        
        # Если чанки получились слишком маленькие, объединяем их
        if chunks_with_metadata:
            # Объединяем очень маленькие чанки
            merged_chunks = []
            i = 0
            while i < len(chunks_with_metadata):
                current = chunks_with_metadata[i]
                
                # Если чанк слишком маленький и не последний, пытаемся объединить
                if len(current['content']) < chunk_size * 0.3 and i < len(chunks_with_metadata) - 1:
                    next_chunk = chunks_with_metadata[i + 1]
                    combined = current['content'] + " " + next_chunk['content']
                    
                    if len(combined) <= chunk_size * 1.5:
                        merged_chunks.append({
                            'content': combined,
                            'level': 'merged',
                            'paragraph_index': current['paragraph_index'],
                            'parent_id': current.get('parent_id'),
                            'sentence_start': current.get('sentence_start', 0),
                            'sentence_end': next_chunk.get('sentence_end', 0),
                            'merged_from': [i, i + 1]
                        })
                        i += 2
                        continue
                
                merged_chunks.append(current)
                i += 1
            
            chunks_with_metadata = merged_chunks
        
        return chunks_with_metadata

    def chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        """
        Разбивка текста на чанки с перекрытием (простой метод для обратной совместимости).
        Для сохранения контекста используйте hybrid_chunk_text.
        """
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

    def generate_chunk_id(self, doc_id: str, chunk_index: int) -> str:
        """Генерация уникального ID для чанка"""
        return hashlib.md5(f"{doc_id}_{chunk_index}".encode()).hexdigest()