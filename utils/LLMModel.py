import ollama
import requests
import json
from typing import List, Dict, Any


class LLMModel:
    def __init__(self, model_name: str = "llama3.1:8b-instruct-q4_K_M"):
        self.model_name = model_name
        self._ensure_model_available()

    def _ensure_model_available(self):
        """Проверить, что модель доступна, если нет - скачать"""
        try:
            # Используем прямой HTTP-запрос для проверки доступных моделей
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            
            if response.status_code != 200:
                print(f"Ошибка при проверке моделей: HTTP {response.status_code}")
                print("Продолжаем работу. Модель будет проверена при первом запросе.")
                return
            
            # Получаем список моделей из JSON ответа
            data = response.json()
            models_list = data.get("models", [])
            
            # Извлекаем имена моделей
            model_names = []
            for model in models_list:
                if isinstance(model, dict):
                    model_name = model.get('name') or model.get('model', '')
                    if model_name:
                        model_names.append(model_name)
                        # Если имя модели содержит тег, проверяем также короткое имя
                        if ':' in model_name:
                            short_name = model_name.split(':')[0]
                            model_names.append(short_name)

            # Проверяем наличие модели (прямое совпадение или частичное)
            model_found = False
            for available_name in model_names:
                if self.model_name == available_name or self.model_name in available_name or available_name in self.model_name:
                    model_found = True
                    break

            if not model_found:
                print(f"Модель {self.model_name} не найдена. Скачивание...")
                try:
                    ollama.pull(self.model_name)
                    print("Модель успешно скачана!")
                except Exception as pull_error:
                    print(f"Ошибка при скачивании модели: {pull_error}")
                    print("Продолжаем работу. Модель будет проверена при первом запросе.")
            else:
                print(f"Модель {self.model_name} доступна")
                
        except requests.exceptions.ConnectionError:
            print("Не удалось подключиться к Ollama сервису")
            print("Продолжаем работу. Модель будет проверена при первом запросе.")
        except requests.exceptions.Timeout:
            print("Таймаут при подключении к Ollama сервису")
            print("Продолжаем работу. Модель будет проверена при первом запросе.")
        except json.JSONDecodeError as e:
            print(f"Ошибка при парсинге ответа от Ollama: {e}")
            print("Продолжаем работу. Модель будет проверена при первом запросе.")
        except Exception as e:
            print(f"Ошибка при проверке модели: {e}")
            print("Продолжаем работу. Модель будет проверена при первом запросе.")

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
                'context_used': len(context),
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
