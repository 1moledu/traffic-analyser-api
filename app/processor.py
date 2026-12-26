import cv2
import numpy as np
from ultralytics import YOLO

# Classes COCO para veículos: 2=carro, 3=moto, 5=ônibus, 7=caminhão
VEHICLE_CLASSES = [2, 3, 5, 7]


class TrafficAnalyzer:
    def __init__(self, model_path: str = "yolo11n.pt"):
        self.model = YOLO(model_path)

    @staticmethod
    def _draw_label(
        frame: np.ndarray,
        text: str,
        x: int,
        y: int,
        bg_color: tuple = (0, 200, 0),
        text_color: tuple = (0, 0, 0),
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Garante que a etiqueta não saia para fora do topo do vídeo
        y = max(y, text_h + 10)

        cv2.rectangle(
            frame,
            (x, y - text_h - baseline - 6),
            (x + text_w + 8, y),
            bg_color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (x + 4, y - baseline - 3),
            font,
            scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    def process_video(
        self,
        input_path: str,
        output_path: str,
        line_a_y: int = 350,
        line_b_y: int = 550,
        real_distance_meters: float = 45.0,
        min_box_area: int = 2500,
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

        # Ignora detecções muito acima da primeira linha (carros distantes no horizonte)
        roi_y_min = max(0, min(line_a_y, line_b_y) - 150)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                verbose=False,
            )

            # Desenha as linhas de medição
            cv2.line(frame, (0, line_a_y), (width, line_a_y), (255, 220, 0), 2)
            cv2.line(frame, (0, line_b_y), (width, line_b_y), (0, 0, 255), 2)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cy = int((y1 + y2) / 2)
                    box_area = (x2 - x1) * (y2 - y1)

                    # Filtra carros muito pequenos ou muito distantes no topo
                    if cy < roi_y_min or box_area < min_box_area:
                        continue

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

                    # Muda a cor da caixa quando o veículo já tem velocidade medida
                    if track_id in speeds_kmh:
                        color = (0, 215, 255)  # Amarelo/dourado
                        label = f"ID {track_id} | {speeds_kmh[track_id]} km/h"
                    else:
                        color = (0, 220, 0)    # Verde
                        label = f"ID {track_id}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    self._draw_label(frame, label, x1, y1, bg_color=color, text_color=(0, 0, 0))

            # HUD com fundo escuro no canto superior esquerdo
            current_avg = (
                round(float(np.mean(list(speeds_kmh.values()))), 1)
                if speeds_kmh else 0.0
            )
            cv2.rectangle(frame, (15, 15), (340, 95), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Veiculos: {len(counted_ids)}",
                (28, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Vel. media: {current_avg} km/h",
                (28, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 215, 255),
                2,
                cv2.LINE_AA,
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