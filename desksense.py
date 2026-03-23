import cv2
import time
import argparse
from ultralytics import YOLO

PERSON_CLASS_ID = 0
CELL_PHONE_CLASS_ID = 67
CUP_CLASS_ID = 41
BOTTLE_CLASS_ID = 39

TARGET_CLASSES = {PERSON_CLASS_ID, CELL_PHONE_CLASS_ID, CUP_CLASS_ID, BOTTLE_CLASS_ID}

PERSON_AWAY_THRESHOLD = 5
PHONE_DISTRACTION_THRESHOLD = 2
HYDRATION_REMINDER_THRESHOLD = 30

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
BLUE = (255, 180, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK_GRAY = (40, 40, 40)
ORANGE = (0, 165, 255)


def draw_text_with_background(frame, text, position, font_scale=0.7,
                               color=WHITE, bg_color=BLACK, thickness=2,
                               padding=8):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    cv2.rectangle(frame,
                  (x - padding, y - text_h - padding),
                  (x + text_w + padding, y + baseline + padding),
                  bg_color, cv2.FILLED)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness,
                cv2.LINE_AA)


def draw_hud_panel(frame, lines, start_y=10, bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    padding = 10
    line_height = 28

    max_w = 0
    for text, _ in lines:
        (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
        max_w = max(max_w, tw)

    panel_w = max_w + 2 * padding + 20
    panel_h = len(lines) * line_height + 2 * padding

    overlay = frame.copy()
    cv2.rectangle(overlay, (5, start_y), (5 + panel_w, start_y + panel_h),
                  bg_color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.rectangle(frame, (5, start_y), (5 + panel_w, start_y + panel_h),
                  (100, 100, 100), 1)

    for i, (text, color) in enumerate(lines):
        y = start_y + padding + (i + 1) * line_height - 5
        cv2.putText(frame, text, (15, y), font, font_scale, color, thickness,
                    cv2.LINE_AA)


def draw_bounding_box(frame, box, label, color, thickness=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, cv2.FILLED)
    cv2.putText(frame, label, (x1 + 4, y1 - 5), font, font_scale, WHITE, 2,
                cv2.LINE_AA)


def format_duration(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}h {mins}m"


def main():
    parser = argparse.ArgumentParser(description="DeskSense - Smart Workspace Monitor")
    parser.add_argument("--source", default="0",
                        help="Video source: camera index (0,1,...) or path to video file")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO model weights (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="Detection confidence threshold (default: 0.4)")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("[DeskSense] Error: Could not open video source.")
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[DeskSense] Starting monitor on source: {args.source} ({frame_w}x{frame_h})")
    model = YOLO(args.model)

    current_time = time.time()
    last_person_seen_time = current_time
    person_present = False
    phone_first_seen_time = None
    phone_detected_now = False
    last_drink_time = current_time
    drink_detected_now = False
    frame_count = 0
    system_state = "Initializing..."

    while True:
        ret, frame = cap.read()
        if not ret:
            if isinstance(source, str) and not source.isdigit():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break

        current_time = time.time()
        frame_count += 1

        results = model(frame, conf=args.conf, verbose=False)

        person_detected = False
        phone_detected = False
        drink_detected = False

        person_boxes = []
        phone_boxes = []
        drink_boxes = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in TARGET_CLASSES:
                    continue

                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()

                if cls_id == PERSON_CLASS_ID:
                    person_detected = True
                    person_boxes.append((xyxy, conf))
                elif cls_id == CELL_PHONE_CLASS_ID:
                    phone_detected = True
                    phone_boxes.append((xyxy, conf))
                elif cls_id in (CUP_CLASS_ID, BOTTLE_CLASS_ID):
                    drink_detected = True
                    drink_boxes.append((xyxy, conf, cls_id))

        if person_detected:
            last_person_seen_time = current_time
            person_present = True
        else:
            time_since_person = current_time - last_person_seen_time
            if time_since_person > PERSON_AWAY_THRESHOLD:
                person_present = False

        if phone_detected:
            if phone_first_seen_time is None:
                phone_first_seen_time = current_time
            phone_detected_now = True
        else:
            phone_first_seen_time = None
            phone_detected_now = False

        phone_duration = 0
        if phone_first_seen_time is not None:
            phone_duration = current_time - phone_first_seen_time

        if drink_detected:
            last_drink_time = current_time
            drink_detected_now = True
        else:
            drink_detected_now = False

        time_since_drink = current_time - last_drink_time

        is_phone_distracted = (phone_detected_now and
                               phone_duration > PHONE_DISTRACTION_THRESHOLD)
        is_dehydrated = (time_since_drink > HYDRATION_REMINDER_THRESHOLD)

        if not person_present:
            system_state = "Empty Desk"
            box_color = YELLOW
        elif is_phone_distracted:
            system_state = "Distracted"
            box_color = RED
        elif is_dehydrated:
            system_state = "Dehydrated"
            box_color = BLUE
        else:
            system_state = "Deep Work"
            box_color = GREEN

        for (xyxy, conf) in person_boxes:
            if system_state == "Deep Work":
                draw_bounding_box(frame, xyxy, f"Person {conf:.0%}", GREEN)
            elif system_state == "Distracted":
                draw_bounding_box(frame, xyxy, f"Person {conf:.0%}", RED)
            elif system_state == "Dehydrated":
                draw_bounding_box(frame, xyxy, f"Person {conf:.0%}", BLUE)
            else:
                draw_bounding_box(frame, xyxy, f"Person {conf:.0%}", YELLOW)

        for (xyxy, conf) in phone_boxes:
            draw_bounding_box(frame, xyxy, f"Phone {conf:.0%}", RED, thickness=3)

        for (xyxy, conf, cls_id) in drink_boxes:
            label = "Cup" if cls_id == CUP_CLASS_ID else "Bottle"
            draw_bounding_box(frame, xyxy, f"{label} {conf:.0%}", BLUE)

        hud_lines = [
            ("DeskSense v1.0", WHITE),
        ]

        if system_state == "Empty Desk":
            away_time = current_time - last_person_seen_time
            hud_lines.append((f"State: {system_state}", YELLOW))
            hud_lines.append(("System Paused: User Away", YELLOW))
            hud_lines.append((f"Away for: {format_duration(away_time)}", YELLOW))
            hud_lines.append(("(Timers paused)", YELLOW))

        elif system_state == "Deep Work":
            hud_lines.append((f"State: {system_state}", GREEN))
            hud_lines.append(("Status: Focusing", GREEN))
            remaining = HYDRATION_REMINDER_THRESHOLD - time_since_drink
            if remaining > 0:
                hud_lines.append((f"Hydration OK ({format_duration(remaining)} left)",
                                  GREEN))
            hud_lines.append((f"Last drink: {format_duration(time_since_drink)} ago",
                              WHITE))

        elif system_state == "Distracted":
            hud_lines.append((f"State: {system_state}", RED))

            if (frame_count // 10) % 2 == 0:
                hud_lines.append(("WARNING: PUT PHONE AWAY", RED))
            else:
                hud_lines.append(("WARNING: PUT PHONE AWAY", ORANGE))

            hud_lines.append((f"Phone detected: {format_duration(phone_duration)}",
                              RED))

            if is_dehydrated:
                hud_lines.append(("HEALTH ALERT: Drink Water!", BLUE))
                hud_lines.append((f"No drink for: {format_duration(time_since_drink)}",
                                  BLUE))

        elif system_state == "Dehydrated":
            hud_lines.append((f"State: {system_state}", BLUE))
            hud_lines.append(("HEALTH ALERT: Drink Water", BLUE))
            hud_lines.append((f"No drink for: {format_duration(time_since_drink)}",
                              BLUE))

        det_parts = []
        if person_detected:
            det_parts.append("Person")
        if phone_detected:
            det_parts.append("Phone")
        if drink_detected:
            det_parts.append("Cup/Bottle")
        det_text = "Detected: " + (", ".join(det_parts) if det_parts else "Nothing")
        hud_lines.append((det_text, WHITE))

        draw_hud_panel(frame, hud_lines)

        if system_state == "Distracted" and (frame_count // 10) % 2 == 0:
            warning_text = "PUT PHONE AWAY!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 4
            (tw, th), _ = cv2.getTextSize(warning_text, font, font_scale, thickness)
            cx = (frame_w - tw) // 2
            cy = frame_h - 60

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, cy - th - 20), (frame_w, cy + 20),
                          (0, 0, 150), cv2.FILLED)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, warning_text, (cx, cy), font, font_scale,
                        WHITE, thickness, cv2.LINE_AA)

        if system_state == "Dehydrated":
            alert_text = "DRINK WATER!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            (tw, th), _ = cv2.getTextSize(alert_text, font, font_scale, thickness)
            cx = (frame_w - tw) // 2
            cy = frame_h - 60

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, cy - th - 20), (frame_w, cy + 20),
                          (200, 100, 0), cv2.FILLED)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, alert_text, (cx, cy), font, font_scale,
                        WHITE, thickness, cv2.LINE_AA)

        bar_color = {
            "Empty Desk": YELLOW,
            "Deep Work": GREEN,
            "Distracted": RED,
            "Dehydrated": BLUE,
        }.get(system_state, WHITE)

        cv2.rectangle(frame, (0, frame_h - 30), (frame_w, frame_h),
                      DARK_GRAY, cv2.FILLED)
        cv2.line(frame, (0, frame_h - 30), (frame_w, frame_h - 30), bar_color, 2)

        status_text = f"DeskSense | State: {system_state} | Press 'q' to quit"
        cv2.putText(frame, status_text, (10, frame_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_color, 1, cv2.LINE_AA)

        cv2.imshow("DeskSense - Smart Workspace Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
