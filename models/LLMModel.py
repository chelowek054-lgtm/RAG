import ollama
from typing import List, Dict, Any


class LLMModel:
    def __init__(self, model_name: str = "llama3.1:8b-instruct"):
        self.model_name = model_name
        self._ensure_model_available()

    def _ensure_model_available(self):
        """Проверить, что модель доступна, если нет - скачать"""
        try:
            models = ollama.list()
            model_names = [model['name'] for model in models['models']]

            if self.model_name not in model_names:
                print(f"Модель {self.model_name} не найдена. Скачивание...")
                ollama.pull(self.model_name)
                print("Модель успешно скачана!")
        except Exception as e:
            print(f"Ошибка при проверке модели: {e}")

    def generate_response(self, query: str, context: List[str],
                          system_prompt: str = None) -> Dict[str, Any]:
        """Генерация ответа на основе контекста"""

        default_system_prompt = """Ты - полезный AI-ассистент. Отвечай на вопросы пользователя 
        ИСКЛЮЧИТЕЛЬНО на основе предоставленного контекста. Если в контексте нет информации 
        для ответа на вопрос, честно скажи: "Я не нашел информации по этому вопросу в предоставленных документах"."""

        system_content = system_prompt or default_system_prompt

        # Формируем контекст для промпта
        context_text = "\n\n".join([f"Документ {i + 1}:\n{doc}" for i, doc in enumerate(context)])

        prompt = f"""Контекст:
{context_text}

Вопрос: {query}

Основываясь строго на предоставленном контексте, дай точный и развернутый ответ."""

        try:
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                system=system_content,
                options={
                    'temperature': 0.3,
                    'top_p': 0.9,
                    'num_ctx': 4096  # Размер контекста
                }
            )

            return {
                'response': response['response'],
                'context_used': len(context),
                'model': self.model_name,
                'prompt_eval_count': response.get('prompt_eval_count', 0),
                'eval_count': response.get('eval_count', 0)
            }

        except Exception as e:
            return {
                'response': f"Ошибка при генерации ответа: {str(e)}",
                'error': True
            }

    def chat(self, message: str, history: List[Dict] = None) -> Dict[str, Any]:
        """Чат-интерфейс с историей сообщений"""
        messages = history or []
        messages.append({'role': 'user', 'content': message})

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=messages
            )

            return {
                'response': response['message']['content'],
                'history': messages + [{'role': 'assistant', 'content': response['message']['content']}]
            }
        except Exception as e:
            return {
                'response': f"Ошибка: {str(e)}",
                'error': True
            }