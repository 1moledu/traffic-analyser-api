import cv2
import numpy as np
from ultralytics import YOLO

# Classes COCO para veículos: 2=carro, 3=moto, 5=ônibus, 7=caminhão
VEHICLE_CLASSES = [2, 3, 5, 7]

class TrafficAnalyzer:
    def __init__(self, model_path: str = "yolo11n.pt"):
        self.model = YOLO(model_path)

    def process_video(
        self,
        input_path: str,
        output_path: str,
        line_a_y: int = 350,
        line_b_y: int = 550,
        real_distance_meters: float = 20.0,
    ) -> dict:
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        cross_frame_a = {}   # {track_id: frame_index}
        speeds_kmh = {}      # {track_id: speed}
        counted_ids = set()
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # Detecção + Rastreamento com ByteTrack
            results = self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                verbose=False,
            )

            # Desenha as linhas de medição
            cv2.line(frame, (0, line_a_y), (width, line_a_y), (255, 255, 0), 2)
            cv2.line(frame, (0, line_b_y), (width, line_b_y), (0, 0, 255), 2)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cy = int((y1 + y2) / 2)

                    # Registra passagem na Linha A
                    if abs(cy - line_a_y) < 15 and track_id not in cross_frame_a:
                        cross_frame_a[track_id] = frame_idx

                    # Calcula velocidade ao cruzar a Linha B
                    if abs(cy - line_b_y) < 15 and track_id in cross_frame_a:
                        if track_id not in counted_ids:
                            elapsed_frames = frame_idx - cross_frame_a[track_id]
                            if elapsed_frames > 0:
                                elapsed_sec = elapsed_frames / fps
                                speed_ms = real_distance_meters / elapsed_sec
                                speeds_kmh[track_id] = round(speed_ms * 3.6, 1)
                                counted_ids.add(track_id)

                    # Desenha bounding box e label
                    label = f"ID {track_id}"
                    if track_id in speeds_kmh:
                        label += f" | {speeds_kmh[track_id]} km/h"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )

            # HUD com contagem total
            cv2.putText(
                frame, f"Veiculos contados: {len(counted_ids)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
            )
            out.write(frame)

        cap.release()
        out.release()

        avg_speed = (
            round(float(np.mean(list(speeds_kmh.values()))), 1)
            if speeds_kmh else 0.0
        )

        return {
            "total_vehicles": len(counted_ids),
            "average_speed_kmh": avg_speed,
            "vehicle_speeds": speeds_kmh,
            "output_video": output_path,
        }