FROM python:3.11-slim

# Evita arquivos .pyc e garante logs em tempo real no terminal da nuvem
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1. Dependências de sistema (apenas o essencial, sem pacotes recomendados extras)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# 2. Instala PyTorch versão CPU primeiro (camada pesada, fica em cache)
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# 3. Copia e instala o restante das dependências (só roda de novo se requirements.txt mudar)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Baixa o modelo YOLO durante o build (evita atraso no cold start na nuvem)
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

# 5. Copia o código da aplicação por último (muda com mais frequência)
COPY ./app ./app

EXPOSE 8000

# Usa a variável $PORT da nuvem se existir; caso contrário, usa 8000 localmente
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]