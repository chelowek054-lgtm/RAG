"""
Веб-интерфейс для RAG системы на основе Streamlit
"""

import streamlit as st
import sys
from pathlib import Path

# Добавляем корневую директорию в путь для импортов
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from main import RAGSystem


# Настройка страницы
st.set_page_config(
    page_title="RAG Система",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Кастомные стили
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        color: #212121;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
        color: #1565C0;
    }
    .assistant-message {
        background-color: #f1f8e9;
        border-left: 4px solid #4CAF50;
        color: #2E7D32;
    }
    .info-box {
        padding: 1rem;
        background-color: #fff3e0;
        border-radius: 0.5rem;
        border-left: 4px solid #FF9800;
        margin-bottom: 1rem;
        color: #E65100;
    }
    .success-box {
        padding: 1rem;
        background-color: #e8f5e9;
        border-radius: 0.5rem;
        border-left: 4px solid #4CAF50;
        margin-bottom: 1rem;
        color: #1B5E20;
    }
    .error-box {
        padding: 1rem;
        background-color: #ffebee;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
        margin-bottom: 1rem;
        color: #B71C1C;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def init_rag_system(auto_initialize=False):
    """Инициализация RAG системы с кэшированием"""
    return RAGSystem(auto_initialize=auto_initialize)


def main():
    # Заголовок
    st.markdown('<h1 class="main-header">🤖 RAG Система</h1>', unsafe_allow_html=True)
    
    # Инициализация системы
    if 'rag_system' not in st.session_state:
        with st.spinner("Инициализация RAG системы..."):
            st.session_state.rag_system = init_rag_system(auto_initialize=False)
    
    # Инициализация истории чата
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Инициализация статуса системы
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False
    
    # Сайдбар с информацией о системе
    with st.sidebar:
        st.header("ℹ️ Информация о системе")
        
        if st.button("🔄 Обновить индексы", use_container_width=True):
            with st.spinner("Индексация документов..."):
                result = st.session_state.rag_system.initialize_system()
                if result['status'] == 'success':
                    st.success("Индексация завершена!")
                    st.session_state.system_initialized = True
                else:
                    st.error(f"Ошибка: {result.get('message', 'Неизвестная ошибка')}")
        
        st.divider()
        
        # Информация о системе
        try:
            system_info = st.session_state.rag_system.get_system_info()
            st.subheader("📊 Статистика")
            st.write(f"**Документов в базе:** {system_info['vector_db']['documents_count']}")
            st.write(f"**Модель:** {system_info['llm_model']}")
        except Exception as e:
            st.warning(f"Не удалось получить информацию: {e}")
        
        st.divider()
        
        # Кнопка очистки истории
        if st.button("🗑️ Очистить историю чата", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    # Вкладки
    tab1, tab2 = st.tabs(["💬 Чат", "📄 Добавить документы"])
    
    # Вкладка 1: Чат
    with tab1:
        st.header("💬 Чат с RAG системой")
        
        # Информация о первом запуске
        if not st.session_state.system_initialized and len(st.session_state.chat_history) == 0:
            st.markdown("""
            <div class="info-box">
                <strong>ℹ️ Информация:</strong><br>
                Для начала работы нажмите кнопку "Обновить индексы" в боковой панели, 
                чтобы проиндексировать документы из папки ./store
            </div>
            """, unsafe_allow_html=True)
        
        # Отображение истории чата
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_history:
                if message['role'] == 'user':
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>👤 Вы:</strong><br>
                        {message['content']}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message assistant-message">
                        <strong>🤖 Ассистент:</strong><br>
                        {message['content']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Показываем метаданные если есть
                    if 'metadata' in message:
                        with st.expander("📊 Детали ответа"):
                            metadata = message['metadata']
                            st.write(f"**Контекстов использовано:** {metadata.get('context_used', 0)}")
                            if 'model_info' in metadata and metadata['model_info']:
                                model_info = metadata['model_info']
                                st.write(f"**Модель:** {model_info.get('model', 'N/A')}")
                                st.write(f"**Токенов промпта:** {model_info.get('prompt_tokens', 0)}")
                                st.write(f"**Токенов ответа:** {model_info.get('completion_tokens', 0)}")
        
        # Форма для ввода вопроса
        st.divider()
        
        with st.form("chat_form", clear_on_submit=True):
            question = st.text_area(
                "Задайте вопрос:",
                height=100,
                placeholder="Введите ваш вопрос здесь...",
                key="question_input"
            )
            
            col1, col2 = st.columns([4, 1])
            with col2:
                n_results = st.slider("Контекстов:", min_value=3, max_value=10, value=5, step=1)
            
            submit_button = st.form_submit_button("📤 Отправить", use_container_width=True)
        
        # Обработка вопроса
        if submit_button and question.strip():
            # Добавляем вопрос в историю
            st.session_state.chat_history.append({
                'role': 'user',
                'content': question
            })
            
            # Получаем ответ
            with st.spinner("Поиск информации и генерация ответа..."):
                try:
                    response = st.session_state.rag_system.ask_question(question, n_results=n_results)
                    
                    # Добавляем ответ в историю
                    response_text = response.get('response', 'Не удалось получить ответ')
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': response_text,
                        'metadata': {
                            'context_used': response.get('context_used', 0),
                            'model_info': response.get('model_info', {})
                        }
                    })
                    
                    # Показываем ошибку если есть
                    if response.get('error'):
                        st.error(f"Ошибка: {response_text}")
                    
                    st.rerun()
                    
                except Exception as e:
                    error_msg = f"Произошла ошибка: {str(e)}"
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': error_msg
                    })
                    st.error(error_msg)
                    st.rerun()
    
    # Вкладка 2: Добавление документов
    with tab2:
        st.header("📄 Добавить документы")
        
        st.markdown("""
        <div class="info-box">
            <strong>ℹ️ Поддерживаемые форматы:</strong><br>
            • Текстовые файлы (.txt, .md)<br>
            • PDF документы (.pdf)<br>
            • Документы Word (.docx)
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Загрузка файла
        st.subheader("📤 Загрузить файл")
        uploaded_file = st.file_uploader(
            "Выберите файл для добавления",
            type=['txt', 'md', 'pdf', 'docx'],
            help="Выберите файл для индексации"
        )
        
        if uploaded_file is not None:
            # Сохраняем файл временно
            temp_dir = Path("./store")
            temp_dir.mkdir(exist_ok=True)
            
            file_path = temp_dir / uploaded_file.name
            
            # Показываем информацию о файле
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Имя файла:** {uploaded_file.name}")
            with col2:
                st.write(f"**Размер:** {uploaded_file.size / 1024:.2f} KB")
            
            # Сохраняем файл
            if st.button("💾 Сохранить и индексировать", use_container_width=True):
                try:
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    with st.spinner(f"Индексация файла {uploaded_file.name}..."):
                        result = st.session_state.rag_system.add_document(str(file_path))
                        
                        if result['status'] == 'success':
                            st.markdown(f"""
                            <div class="success-box">
                                <strong>✅ Успешно!</strong><br>
                                Файл добавлен в базу знаний.<br>
                                <strong>Добавлено чанков:</strong> {result.get('chunks_added', 0)}
                            </div>
                            """, unsafe_allow_html=True)
                            st.balloons()
                        else:
                            error_msg = result.get('message', 'Неизвестная ошибка')
                            st.markdown(f"""
                            <div class="error-box">
                                <strong>❌ Ошибка:</strong><br>
                                {error_msg}
                            </div>
                            """, unsafe_allow_html=True)
                            
                except Exception as e:
                    st.error(f"Ошибка при обработке файла: {str(e)}")
        
        st.divider()
        
        # Список файлов в директории
        st.subheader("📁 Файлы в директории ./store")
        
        store_dir = Path("./store")
        if store_dir.exists():
            files = list(store_dir.glob("*.*"))
            supported_extensions = {'.txt', '.md', '.pdf', '.docx'}
            filtered_files = [f for f in files if f.suffix.lower() in supported_extensions]
            
            if filtered_files:
                for file_path in filtered_files:
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.write(f"📄 {file_path.name}")
                    with col2:
                        file_size = file_path.stat().st_size / 1024
                        st.write(f"{file_size:.2f} KB")
                    with col3:
                        if st.button("🔄 Переиндексировать", key=f"reindex_{file_path.name}"):
                            with st.spinner(f"Индексация {file_path.name}..."):
                                result = st.session_state.rag_system.add_document(str(file_path))
                                if result['status'] == 'success':
                                    st.success(f"Файл {file_path.name} переиндексирован!")
                                    st.rerun()
                                else:
                                    st.error(f"Ошибка: {result.get('message', 'Неизвестная ошибка')}")
                st.divider()
            else:
                st.info("📂 В директории ./store нет поддерживаемых файлов")
        else:
            st.warning("📂 Директория ./store не существует")


if __name__ == "__main__":
    main()

