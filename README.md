# Sentiment Analysis with BERT

Проект для анализа тональности текста с использованием fine-tuned BERT модели, упакованный в Docker контейнеры с веб-интерфейсом.

## 🚀 Особенности
- Модель: BERT-base-uncased, дообученная на отзывах Amazon
- Бэкенд: FastAPI с асинхронной обработкой запросов
- Фронтенд: Streamlit с интерактивным интерфейсом
- Контейнеризация: Docker + Docker Compose
- Автоматическое развертывание: Полностью containerized решение

## ⚡ Быстрый старт
### Предварительные требования
- Docker Desktop 
- Docker Compose
- 4GB+ свободной оперативной памяти

``` bash
# Клонируем репозиторий с GitHub
git clone https://github.com/KarmaNastigla/SentimentAnalysis

# Переходим в директорию проекта 
cd SentimentAnalysis

# Собираем и запускаем контейнеры
docker-compose up --build

# Чтобы остановить контейнеры выполните:
# docker-compose down 
```

### После запуска откройте в браузере:

- 🖥 Интерфейс: http://localhost:8501
- 📚 API Docs: http://localhost:8000/docs
