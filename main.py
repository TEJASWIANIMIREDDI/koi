import cv2
import xml.etree.ElementTree as ET
import numpy as np
import sys

# ----------------- CONFIG -----------------
VIDEO_PATH = "input_video.mp4"
XML_PATH = "annotations.xml"
OUTPUT_PATH = "output.mp4"

# Object colors (BGR)
COLORS = {
    "forklift": (255, 0, 0),        # Blue
    "forklift_pole": (0, 255, 255), # Yellow
    "forklift_teeth": (0, 0, 255),  # Red
    "pallet": (0, 255, 0),          # Green
}

FILL_ALPHA = 0.3
BORDER_THICKNESS = 3

# Fixed column for forklift demo
FIXED_COLUMN = 5

# Row thresholds (pixels from top, adjust based on video)
ROW_THRESHOLDS = {
    "A": 0.75,  # 75% from top = bottom row
    "B": 0.55,
    "C": 0.35,
    "D": 0.15,  # 15% from top = top row
}

# Frame offset (if annotations are ahead/behind)
FRAME_OFFSET = 0  # adjust if needed (e.g., 3)

# ------------------------------------------

# Parse CVAT XML
def parse_cvat(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print("❌ XML parsing failed:", e)
        sys.exit(1)

    frame_map = {}
    for track in root.findall("track"):
        track_id = track.attrib.get("id", "1")
        label = track.attrib.get("label", "unknown")

        for box in track.findall("box"):
            frame = int(box.attrib["frame"])
            outside = box.attrib.get("outside", "0")
            if outside == "1":
                continue

            x1 = int(float(box.attrib["xtl"]))
            y1 = int(float(box.attrib["ytl"]))
            x2 = int(float(box.attrib["xbr"]))
            y2 = int(float(box.attrib["ybr"]))

            frame_map.setdefault(frame, []).append(
                (track_id, label, (x1, y1, x2, y2))
            )
    print(f"✅ XML loaded | Frames with annotations: {len(frame_map)}")
    return frame_map

# Draw filled rectangle with border
def draw_box(frame, bbox, color):
    x1, y1, x2, y2 = bbox
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, FILL_ALPHA, frame, 1-FILL_ALPHA, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BORDER_THICKNESS)

# Calculate shelf row based on teeth Y coordinate
def get_row(frame_height, teeth_y):
    for row, thresh in ROW_THRESHOLDS.items():
        if teeth_y >= int(frame_height * thresh):
            return row
    return "D"

# Main function
def main():
    annotations = parse_cvat(XML_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ Cannot open video")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        objects = annotations.get(frame_id + FRAME_OFFSET, [])

        forklift_teeth_y = None
        forklift_id = "1"  # default

        for track_id, label, bbox in objects:
            color = COLORS.get(label, (255,255,255))
            draw_box(frame, bbox, color)

            if label == "forklift_teeth":
                # Use bottom of teeth for row calculation
                forklift_teeth_y = bbox[3]
                forklift_id = track_id

        # Calculate row
        row = get_row(height, forklift_teeth_y) if forklift_teeth_y else "A"

        # Draw overlay text
        cv2.rectangle(frame, (10,10), (350,55), (0,0,0), -1)
        cv2.putText(
            frame,
            f"Forklift {forklift_id} Teeth {FIXED_COLUMN}-{row}",
            (20,42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()
    print("✅ output.mp4 created successfully")

if __name__ == "__main__":
    main()
