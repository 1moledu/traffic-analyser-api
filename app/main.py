import os
import shutil
import uuid
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import FileResponse
from app.processor import TrafficAnalyzer

app = FastAPI(title="Traffic Analyzer & Speed Estimation API")

os.makedirs("outputs", exist_ok=True)
analyzer = TrafficAnalyzer(model_path="yolo11n.pt")

@app.post("/analyze")
async def analyze_traffic(
    file: UploadFile = File(...),
    line_a_y: int = Query(350, description="Posição Y da linha inicial"),
    line_b_y: int = Query(550, description="Posição Y da linha final"),
    distance_meters: float = Query(20.0, description="Distância real entre as linhas (m)"),
):
    job_id = str(uuid.uuid4())[:8]
    input_path = f"outputs/{job_id}_input.mp4"
    output_path = f"outputs/{job_id}_output.mp4"

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    metrics = analyzer.process_video(
        input_path=input_path,
        output_path=output_path,
        line_a_y=line_a_y,
        line_b_y=line_b_y,
        real_distance_meters=distance_meters,
    )

    os.remove(input_path)
    return {"job_id": job_id, "metrics": metrics}

@app.get("/download/{job_id}")
def download_video(job_id: str):
    path = f"outputs/{job_id}_output.mp4"
    return FileResponse(path, media_type="video/mp4", filename=f"analyzed_{job_id}.mp4")