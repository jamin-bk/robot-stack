FROM python:3.11-slim

WORKDIR /app

# Системные зависимости: инструменты сборки + библиотеки для OpenCV/InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Обновляем pip и ставим инструменты для сборки Python-расширений
RUN pip install --no-cache-dir --upgrade pip setuptools wheel cython

# numpy нужен до сборки insightface
RUN pip install --no-cache-dir numpy==1.26.4

# insightface требует компиляции
RUN pip install --no-cache-dir insightface==0.7.3

# Остальные зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
