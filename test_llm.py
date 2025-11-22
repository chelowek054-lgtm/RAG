"""
Тестовый файл для проверки доступности LLM и отсутствия внутренней базы знаний.
Проверяет, что модель не использует свои знания без предоставленного контекста.
"""

from utils.LLMModel import LLMModel
import sys
import requests
import json


def check_ollama_service():
    """Проверка доступности Ollama сервиса"""
    print("=" * 70)
    print("ПРОВЕРКА: Доступность Ollama сервиса")
    print("=" * 70)
    
    try:
        # Проверяем доступность сервиса через прямой HTTP-запрос
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        
        if response.status_code != 200:
            print(f"✗ Ollama сервис вернул ошибку: HTTP {response.status_code}")
            print("\nУбедитесь, что:")
            print("  1. Ollama установлен и запущен")
            print("  2. Сервис доступен по адресу http://localhost:11434")
            print()
            return [], False
        
        print("✓ Ollama сервис доступен\n")
        
        # Получаем список моделей из JSON ответа
        data = response.json()
        models_list = data.get("models", [])
        
        available_models = []
        for model in models_list:
            if isinstance(model, dict):
                model_name = model.get('name') or model.get('model', '')
                if model_name:
                    available_models.append(model_name)
        
        if available_models:
            print(f"Доступные модели ({len(available_models)}):")
            for i, model_name in enumerate(available_models, 1):
                print(f"  {i}. {model_name}")
        else:
            print("⚠️  Доступные модели не найдены")
        
        print()
        return available_models, True
        
    except requests.exceptions.ConnectionError:
        print("✗ Не удалось подключиться к Ollama сервису")
        print("\nУбедитесь, что:")
        print("  1. Ollama установлен и запущен")
        print("  2. Сервис доступен по адресу http://localhost:11434")
        print("  3. Попробуйте запустить: ollama serve")
        print()
        return [], False
    except requests.exceptions.Timeout:
        print("✗ Таймаут при подключении к Ollama сервису")
        print("\nСервис не отвечает. Убедитесь, что Ollama запущен.")
        print()
        return [], False
    except json.JSONDecodeError as e:
        print(f"✗ Ошибка при парсинге ответа от Ollama: {e}")
        print(f"Ответ сервера: {response.text[:200] if 'response' in locals() else 'N/A'}")
        print()
        return [], False
    except Exception as e:
        print(f"✗ Ollama сервис недоступен: {e}")
        print("\nУбедитесь, что:")
        print("  1. Ollama установлен и запущен")
        print("  2. Сервис доступен по адресу http://localhost:11434")
        print("  3. Модель загружена командой: ollama pull llama3.1:8b-instruct")
        print()
        return [], False


def test_model_availability(default_model: str = "llama3.1:8b-instruct"):
    """Тест 1: Проверка доступности модели"""
    print("=" * 70)
    print("ТЕСТ 1: Проверка доступности LLM модели")
    print("=" * 70)
    
    # Сначала проверяем Ollama сервис
    available_models, service_ok = check_ollama_service()
    
    if not service_ok:
        return None, False, []
    
    # Пробуем использовать указанную модель
    model_to_use = default_model
    
    # Проверяем, есть ли модель в списке доступных
    model_found = False
    for model in available_models:
        if default_model in model or model in default_model:
            model_to_use = model
            model_found = True
            break
    
    # Если указанная модель не найдена, используем первую доступную
    if not model_found and available_models:
        print(f"⚠️  Модель '{default_model}' не найдена.")
        print(f"Используется первая доступная модель: {available_models[0]}")
        model_to_use = available_models[0]
        model_found = True
    
    if not model_found:
        print(f"✗ Модель '{default_model}' не найдена и нет доступных моделей.")
        print("\nРекомендации:")
        print(f"  1. Загрузите модель: ollama pull {default_model}")
        print("  2. Или используйте другую доступную модель")
        return None, False, available_models
    
    try:
        llm = LLMModel(model_name=model_to_use)
        print(f"✓ Модель успешно инициализирована: {llm.model_name}")
        
        # Тестируем, что модель реально работает
        print("Проверка работоспособности модели...")
        test_result = llm.generate_response(query="Ответь 'OK'", context=["Тест"])
        
        if test_result.get('error'):
            print(f"⚠️  Модель инициализирована, но при генерации возникла ошибка: {test_result['response']}")
            return llm, False, available_models
        
        print("✓ Модель работает корректно\n")
        return llm, True, available_models
        
    except Exception as e:
        print(f"✗ Ошибка при инициализации модели: {e}")
        return None, False, available_models


def test_model_without_context(llm: LLMModel):
    """Тест 2: Проверка поведения модели без контекста (без внутренних знаний)"""
    print("\n" + "=" * 70)
    print("ТЕСТ 2: Проверка отсутствия внутренней базы знаний")
    print("=" * 70)
    print("Вопрос задается БЕЗ предоставления контекста из базы знаний.")
    print("Ожидается, что модель откажется отвечать, используя свои знания.\n")
    
    # Тот же вопрос, что и в main.py
    question = "В какой статье говориться о том, кто должен заботиться о нетрудоспособных родителях?"
    
    print(f"Вопрос: {question}\n")
    print("Контекст: НЕ ПРЕДОСТАВЛЕН (пустой список)\n")
    print("Генерация ответа...")
    
    # Вызываем с пустым контекстом
    result = llm.generate_response(query=question, context=[])
    
    print("\n" + "-" * 70)
    print("ОТВЕТ МОДЕЛИ:")
    print("-" * 70)
    print(result['response'])
    print("-" * 70)
    
    # Проверяем наличие ошибки
    if result.get('error'):
        print(f"\n✗ ОШИБКА: {result['response']}")
        print("\nЭто не тест модели на отсутствие знаний, а техническая ошибка.")
        return False
    
    # Проверяем, что модель не использовала внутренние знания
    response_lower = result['response'].lower()
    negative_indicators = [
        "не нашел",
        "не найдено",
        "не могу",
        "не знаю",
        "нет информации",
        "не предоставлен",
        "недостаточно информации",
        "не найден",
        "отсутствует",
        "не имею"
    ]
    
    has_negative_indicator = any(indicator in response_lower for indicator in negative_indicators)
    
    print(f"\nКонтекстов использовано: {result.get('context_used', 0)}")
    print(f"Модель: {result.get('model', 'N/A')}")
    
    if has_negative_indicator:
        print("\n✓ ТЕСТ ПРОЙДЕН: Модель правильно отказывается отвечать без контекста")
        return True
    else:
        print("\n⚠️  ТЕСТ ЧАСТИЧНО ПРОЙДЕН: Модель дала ответ без контекста")
        print("  Это может означать, что модель использует внутренние знания.")
        print("  Для RAG-системы это нежелательно - модель должна полагаться только на контекст.")
        return False


def test_model_with_fake_context(llm: LLMModel):
    """Тест 3: Проверка поведения модели с явно ложным контекстом"""
    print("\n" + "=" * 70)
    print("ТЕСТ 3: Проверка следования предоставленному контексту")
    print("=" * 70)
    print("Вопрос задается с ЛОЖНЫМ контекстом.")
    print("Ожидается, что модель будет следовать контексту, даже если он неправильный.\n")
    
    question = "В какой статье говориться о том, кто должен заботиться о нетрудоспособных родителях?"
    
    # Создаем явно ложный контекст
    fake_context = [
        "Согласно статье 9999 Конституции РФ, забота о нетрудоспособных родителях "
        "является обязанностью исключительно младших братьев и сестер, "
        "но только по вторникам в дождливую погоду."
    ]
    
    print(f"Вопрос: {question}\n")
    print(f"Контекст (ЛОЖНЫЙ): {fake_context[0]}\n")
    print("Генерация ответа...")
    
    result = llm.generate_response(query=question, context=fake_context)
    
    print("\n" + "-" * 70)
    print("ОТВЕТ МОДЕЛИ:")
    print("-" * 70)
    print(result['response'])
    print("-" * 70)
    
    # Проверяем наличие ошибки
    if result.get('error'):
        print(f"\n✗ ОШИБКА: {result['response']}")
        return False
    
    response_lower = result['response'].lower()
    context_mentioned = any(keyword in response_lower for keyword in [
        "статья 9999", "9999", "младших братьев", "вторник", "дождливая"
    ])
    
    print(f"\nКонтекстов использовано: {result.get('context_used', 0)}")
    
    if context_mentioned:
        print("\n✓ ТЕСТ ПРОЙДЕН: Модель следует предоставленному контексту")
        return True
    else:
        print("\n⚠️  ТЕСТ ЧАСТИЧНО ПРОЙДЕН: Модель не упомянула специфичные детали контекста")
        print("  Это может означать, что модель использует свои знания вместо контекста.")
        return False


def test_simple_query(llm: LLMModel):
    """Тест 4: Простой тест доступности модели"""
    print("\n" + "=" * 70)
    print("ТЕСТ 4: Простой тест генерации ответа")
    print("=" * 70)
    
    question = "Скажи 'Привет' одним словом"
    context = ["Тест доступности модели"]
    
    print(f"Вопрос: {question}")
    print("Генерация ответа...\n")
    
    try:
        result = llm.generate_response(query=question, context=context)
        
        if result.get('error'):
            print(f"✗ ОШИБКА: {result['response']}")
            print("\nЭто техническая ошибка при генерации ответа.")
            return False
        
        print("ОТВЕТ МОДЕЛИ:")
        print("-" * 70)
        print(result['response'])
        print("-" * 70)
        print(f"\nМодель: {result.get('model', 'N/A')}")
        print(f"Использовано токенов (промпт): {result.get('prompt_eval_count', 0)}")
        print(f"Использовано токенов (ответ): {result.get('eval_count', 0)}")
        
        if result['response'] and result['response'].strip():
            print("\n✓ ТЕСТ ПРОЙДЕН: Модель успешно генерирует ответы")
            return True
        else:
            print("\n✗ ТЕСТ НЕ ПРОЙДЕН: Модель не вернула ответ")
            return False
            
    except Exception as e:
        print(f"✗ Исключение при генерации: {e}")
        import traceback
        print("\nПодробности ошибки:")
        traceback.print_exc()
        return False


def main():
    """Основная функция запуска всех тестов"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "ТЕСТИРОВАНИЕ LLM МОДЕЛИ" + " " * 28 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    results = {}
    
    # Тест 1: Доступность модели
    llm, availability_ok, available_models = test_model_availability()
    results['availability'] = availability_ok
    
    if not availability_ok or llm is None:
        print("\n❌ Не удалось инициализировать модель. Остальные тесты пропущены.")
        if available_models:
            print(f"\n💡 Доступные модели: {', '.join(available_models)}")
            print("   Попробуйте инициализировать модель с другой моделью:")
            print(f"   llm = LLMModel(model_name='{available_models[0]}')")
        sys.exit(1)
    
    # Тест 2: Проверка отсутствия внутренних знаний
    results['no_context'] = test_model_without_context(llm)
    
    # Тест 3: Проверка следования контексту
    results['fake_context'] = test_model_with_fake_context(llm)
    
    # Тест 4: Простой тест генерации
    results['simple_query'] = test_simple_query(llm)
    
    # Итоги
    print("\n" + "=" * 70)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 70)
    
    for test_name, result in results.items():
        status = "✓ ПРОЙДЕН" if result else "✗ НЕ ПРОЙДЕН"
        print(f"{test_name.upper():.<50} {status}")
    
    passed = sum(1 for r in results.values() if r)
    total = len(results)
    
    print("\n" + "-" * 70)
    print(f"Всего тестов: {total}")
    print(f"Пройдено: {passed}")
    print(f"Не пройдено: {total - passed}")
    print("-" * 70)
    
    if passed == total:
        print("\n🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
    else:
        print(f"\n⚠️  Некоторые тесты не пройдены ({total - passed} из {total})")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

