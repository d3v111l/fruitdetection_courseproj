import cv2
import time
import os
import glob
import numpy as np
from datetime import datetime
from ultralytics import YOLO
from collections import defaultdict

# config
MODEL_PATH = 'best.pt'
SEARCH_DIR = '.'
LOG_DIR = 'mission_logs'

# presets
PRESETS = {
    "1": {
        "name": "Apple (Standard Mode)",
        "conf": 0.45,         # standard confidence for clearly visible objects
        "iou": 0.50,          # standard overlap threshold
        "min_area": 0.0005,   # ignores small noise, targets medium-sized fruits
        "history_needed": 8,  # moderate stability check
        "aspect_max": 2.0,    # standard shapes
        "dist_k": 600         # coefficient for drone altitude (high value)
    },
    "2": {
        "name": "Orange (Dense Clusters Mode)",
        "conf": 0.40,         # slightly lower threshold
        "iou": 0.35,          # low IOU for clusters
        "min_area": 0.0002,   # detects smaller fruits
        "history_needed": 20, # high stability
        "aspect_max": 1.8,    # round objects
        "dist_k": 600
    },
    "3": {
        "name": "Plum (High Sensitivity Mode)",
        "conf": 0.25,         # low threshold for dark objects
        "iou": 0.45,          # balanced overlap
        "min_area": 0.00015,  # very sensitive to tiny objects
        "history_needed": 10, # requires consistent tracking
        "aspect_max": 2.2,    # elongated shapes
        "dist_k": 600
    },
    "4": {
        "name": "Webcam / Universal Test",
        "conf": 0.50,         # high confidence to reduce false positives up close
        "iou": 0.60,          # allow more overlap for hand manipulation
        "min_area": 0.01,     # objects must be relatively big (close to camera)
        "history_needed": 5,  # quick reaction time
        "aspect_max": 3.0,    # very flexible shape filter
        "dist_k": 40          # low coefficient for close range (~30-50cm)
    }
}

# log functions
def create_mission_report(video_name, preset_name, total_count, duration, avg_fps):
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{LOG_DIR}/log_{timestamp}.txt"
    report_content = (
        f"========================================\n"
        f"       AGRO-DRONE MISSION REPORT        \n"
        f"========================================\n"
        f"Date/Time:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Video Source:   {video_name}\n"
        f"Target Mode:    {preset_name}\n"
        f"----------------------------------------\n"
        f"Duration:       {duration:.2f} sec\n"
        f"Average FPS:    {avg_fps:.1f}\n"
        f"----------------------------------------\n"
        f"TOTAL HARVEST:  {total_count} pcs\n"
        f"========================================\n"
    )
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"\nREPORT SAVED: {filename}")

# help functions
def select_video_file():
    extensions = ['*.mp4', '*.mov', '*.avi', '*.mkv']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(SEARCH_DIR, ext)))
    if not files:
        print("Video not found! Place .mp4/.mov files next to the script.")
        exit()
    print("\n--- SELECT VIDEO FILE ---")
    print("0. [WEB-CAMERA] Live Stream")
    for i, f in enumerate(files):
        print(f"{i+1}. {os.path.basename(f)}")
    while True:
        try:
            choice = input("\nEnter number: ")
            if choice == '0': return 0
            idx = int(choice) - 1
            if 0 <= idx < len(files): return files[idx]
        except ValueError: pass

def select_preset():
    print("\n--- SELECT MODE ---")
    for key, val in PRESETS.items():
        print(f"{key}. {val['name']}")
    while True:
        choice = input("Your choice: ")
        if choice in PRESETS: return PRESETS[choice]

def estimate_distance(w, h, coeff):
    avg = (w + h) / 2
    # uses coefficient from preset (600 for drone, 40 for webcam)
    return round(coeff / avg, 2) if avg > 0 else 0

# main
def main():
    print("\nSystem initialization...")
    try:
        model = YOLO(MODEL_PATH)
        model.to('cuda')
        print("GPU System Active")
    except:
        print("GPU Failed, using CPU")
        model = YOLO(MODEL_PATH)

    video_source = select_video_file()
    preset = select_preset()
    source_name = "WebCamera" if video_source == 0 else os.path.basename(video_source)

    cap = cv2.VideoCapture(video_source)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    out = cv2.VideoWriter('mission_replay.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps_src, (w, h))

    # scanning zone
    if preset['name'].startswith("Plum"):
        ZONE_Y1, ZONE_Y2 = int(h * 0.15), int(h * 0.85)
    else:
        ZONE_Y1, ZONE_Y2 = int(h * 0.20), int(h * 0.80)

    track_history = defaultdict(int)
    unique_fruits = set()
    
    # storage for trajectory
    trace_storage = defaultdict(list)
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    start_time = time.time()
    frame_count = 0

    print(f"\nMISSION STARTED: {source_name}")
    print(f"Mode: {preset['name']}")

    while True:
        ret, frame = cap.read()
        if not ret: break

        results = model.track(frame, persist=True, conf=preset['conf'], iou=preset['iou'], verbose=False, tracker="bytetrack.yaml")
        frame_area = w * h

        cv2.line(frame, (0, ZONE_Y1), (w, ZONE_Y1), (0, 200, 255), 1)
        cv2.line(frame, (0, ZONE_Y2), (w, ZONE_Y2), (0, 200, 255), 1)

        # crosshair
        cx, cy = w // 2, h // 2
        cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (200, 200, 200), 1)
        cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (200, 200, 200), 1)

        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x, y, w_box, h_box = box.tolist()
                area = w_box * h_box
                aspect = w_box / h_box

                #filters
                if area < (frame_area * preset['min_area']): continue
                if area > (frame_area * 0.6): continue # slightly increased max area for webcam
                if aspect > preset['aspect_max'] or aspect < 0.25: continue

                #logic
                track_history[track_id] += 1
                is_stable = track_history[track_id] > preset['history_needed']
                in_zone = ZONE_Y1 < y < ZONE_Y2
                
                # trajectory
                trace_storage[track_id].append((float(x), float(y)))
                if len(trace_storage[track_id]) > 30:
                    trace_storage[track_id].pop(0)

                color = (0, 100, 255) 

                if in_zone and is_stable:
                    if track_id not in unique_fruits:
                        unique_fruits.add(track_id)
                    color = (0, 255, 0)

                x1, y1 = int(x - w_box/2), int(y - h_box/2)
                x2, y2 = int(x + w_box/2), int(y + h_box/2)
                
                # visuals
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                points = np.array(trace_storage[track_id], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [points], False, color, 2)
                
                if is_stable:
                    # pass dist_k from preset to function
                    dist = estimate_distance(w_box, h_box, preset['dist_k'])
                    label = f"{dist}m | {conf:.2f}"
                    cv2.putText(frame, label, (x1, y1-5), font, 0.5, color, 1)

        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"MODE: {preset['name']}", (20, 25), font, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"COUNT: {len(unique_fruits)}", (20, 50), font, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 50), font, 0.7, (255, 255, 255), 1)

        cv2.imshow("Drone Vision Output", frame)
        out.write(frame)
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    total_time = time.time() - start_time
    final_fps = frame_count / total_time if total_time > 0 else 0
    create_mission_report(source_name, preset['name'], len(unique_fruits), total_time, final_fps)

if __name__ == "__main__":
    main()