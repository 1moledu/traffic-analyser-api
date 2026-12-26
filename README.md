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