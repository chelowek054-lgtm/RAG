from sentence_transformers import SentenceTransformer
import os


def download_models():
    models = {
        "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
        # "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
        # "paraphrase-multilingual-MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    }

    for local_name, model_name in models.items():
        print(f"Скачивание {model_name}...")
        model = SentenceTransformer(model_name)
        local_path = f"./{local_name}"
        model.save(local_path)
        print(f"Модель сохранена в: {local_path}")


if __name__ == "__main__":
    os.makedirs("./", exist_ok=True)
    download_models()