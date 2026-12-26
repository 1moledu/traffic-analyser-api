# Traffic Analyzer & Speed Estimation API

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-00FFFF)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

API REST containerizada para detecção, rastreamento, contagem e estimativa de velocidade de veículos em vídeos de trânsito utilizando **YOLO11**, **ByteTrack**, **OpenCV** e **FastAPI**.

![Demonstração do Traffic Analyzer](assets/demo.gif)

---

## Funcionalidades

- **Detecção de veículos:** Identifica carros, motos, ônibus e caminhões utilizando `YOLO11n`.
- **Rastreamento persistente:** Mantém o ID único de cada veículo quadro a quadro via **ByteTrack**.
- **Estimativa de velocidade (km/h):** Calcula a velocidade média de cada veículo com base no tempo de travessia entre duas linhas virtuais calibráveis.
- **Filtragem de ruído (ROI):** Ignora veículos muito pequenos ou distantes no horizonte para manter a contagem limpa.
- **Overlay visual (HUD):** Gera um vídeo anotado com bounding boxes dinâmicas (verde em rastreamento, amarelo após medição), IDs, velocidades individuais e painel de métricas em tempo real.
- **Pronto para produção:** `Dockerfile` otimizado com PyTorch CPU, pré-download do modelo no build e suporte a porta dinâmica (`$PORT`) para deploy em nuvem.

---

## Estrutura do Projeto

```text
traffic-analyzer-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # Endpoints FastAPI e gerenciamento de arquivos
│   └── processor.py     # Pipeline YOLO11 + ByteTrack + OpenCV
├── assets/
│   └── demo.gif         # Demonstração do resultado
├── outputs/             # Vídeos processados (ignorado no Git)
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Como Executar o Projeto

**Pré-requisito:** [Docker](https://www.docker.com/) instalado e em execução.

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/1moledu/traffic-analyzer-api.git](https://github.com/1moledu/traffic-analyzer-api.git)
   cd traffic-analyzer-api
   ```

2. **Construa a imagem:**
   ```bash
   docker build -t traffic-analyzer-api .
   ```

3. **Inicie o container:**
   ```bash
   docker run --rm --name traffic-api -p 8000:8000 traffic-analyzer-api
   ```

---

### Como Testar

1. Acesse a documentação interativa (Swagger UI) em: `http://localhost:8000/docs`
2. Abra a rota **`POST /analyze`**, clique em **Try it out** e envie um vídeo `.mp4` de trânsito.
3. Copie o `job_id` retornado no JSON e acesse `http://localhost:8000/download/{job_id}` para baixar o vídeo processado.