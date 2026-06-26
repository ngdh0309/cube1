import cv2
import numpy as np
import sys
import os
import json
import time
from cube_masker import CubeMasker

class UIState:
    def __init__(self):
        self.active_slider_idx = -1
        self.is_dragging = False
        self.mouse_x = -1
        self.mouse_y = -1
        self.save_requested = False
        self.save_flash_time = 0.0  # timestamp for save flash feedback

ui_state = UIState()

def save_mask_params():
    """Save current mask tuning parameters to config.json."""
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    cfg = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = json.load(f)
        except Exception:
            pass
    cfg["mask_white_s_max"]  = sliders[0]["val"]
    cfg["mask_white_v_min"]  = sliders[1]["val"]
    cfg["mask_pink_h_min"]   = sliders[2]["val"]
    cfg["mask_pink_s_min"]   = sliders[3]["val"]
    cfg["mask_pink_v_min"]   = sliders[4]["val"]
    cfg["mask_expand_ratio"] = round(sliders[5]["val"] / 100.0, 4)
    cfg["mask_proj_margin"]  = sliders[6]["val"]
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"[INFO] Mask params saved to {config_path}")
    return True

# Sliders definition (aligned with CubeMasker properties)
sliders = [
    {"name": "White S Max",    "min": 0,   "max": 100, "val": CubeMasker.white_s_max},
    {"name": "White V Min",    "min": 50,  "max": 255, "val": CubeMasker.white_v_min},
    {"name": "Mat H Min",      "min": 0,   "max": 180, "val": CubeMasker.pink_h_min},
    {"name": "Mat S Min",      "min": 0,   "max": 100, "val": CubeMasker.pink_s_min},
    {"name": "Mat V Min",      "min": 0,   "max": 150, "val": CubeMasker.pink_v_min},
    {"name": "Neighbor Exp(%)", "min": 0,  "max": 150, "val": int(CubeMasker.expand_ratio * 100)},
    {"name": "Proj Margin(px)", "min": 0,  "max": 50,  "val": CubeMasker.proj_margin}
]

def draw_custom_hud(img):
    global sliders, ui_state
    h_img, w_img = img.shape[:2]
    panel_w = 350
    panel_h = 470
    px = w_img - panel_w - 25
    py = 25

    # 1. Draw semi-transparent panel background
    overlay = img.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (20, 20, 22), -1)
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (80, 80, 85), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # 2. Draw HUD Title
    cv2.putText(img, "MASK TUNING HUD", (px + 20, py + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 0, 255), 2, cv2.LINE_AA)

    # 3. Draw sliders
    for i, sld in enumerate(sliders):
        y_center = py + 80 + i * 52

        label_text = f"{sld['name']}: {sld['val']}"
        cv2.putText(img, label_text, (px + 20, y_center - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.line(img, (px + 20, y_center), (px + panel_w - 20, y_center), (60, 60, 62), 2, cv2.LINE_AA)

        ratio = (sld["val"] - sld["min"]) / (sld["max"] - sld["min"])
        knob_x = px + 20 + int(ratio * (panel_w - 40))

        knob_color = (255, 0, 255) if i == ui_state.active_slider_idx else (180, 180, 180)
        cv2.circle(img, (knob_x, y_center), 8, knob_color, -1, cv2.LINE_AA)
        cv2.circle(img, (knob_x, y_center), 9, (255, 255, 255), 1, cv2.LINE_AA)

    # 4. Draw Save to Config button
    btn_y1 = py + panel_h - 55
    btn_y2 = py + panel_h - 18
    btn_x1 = px + 20
    btn_x2 = px + panel_w - 20
    elapsed_since_save = time.time() - ui_state.save_flash_time
    if elapsed_since_save < 1.2:
        btn_bg     = (0, 120, 0)
        btn_border = (0, 230, 0)
        btn_text   = "SAVED to config.json"
        btn_col    = (180, 255, 180)
    else:
        btn_bg     = (50, 30, 60)
        btn_border = (180, 0, 255)
        btn_text   = "Save to Config  [S]"
        btn_col    = (200, 130, 255)
    cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_bg, -1)
    cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_border, 1, cv2.LINE_AA)
    cv2.putText(img, btn_text, (btn_x1 + 22, btn_y1 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, btn_col, 1, cv2.LINE_AA)

def mouse_callback(event, x, y, flags, param):
    global sliders, ui_state
    w_img    = param["w_img"]
    panel_w  = 350
    panel_h  = 470
    px = w_img - panel_w - 25
    py = 25

    if event == cv2.EVENT_LBUTTONDOWN:
        # Check Save button click
        btn_y1 = py + panel_h - 55
        btn_y2 = py + panel_h - 18
        btn_x1 = px + 20
        btn_x2 = px + panel_w - 20
        if btn_x1 <= x <= btn_x2 and btn_y1 <= y <= btn_y2:
            ui_state.save_requested = True
            return

        for i in range(len(sliders)):
            y_center = py + 80 + i * 52
            if y_center - 15 <= y <= y_center + 15 and px + 10 <= x <= px + panel_w - 10:
                ui_state.active_slider_idx = i
                ui_state.is_dragging = True
                ratio = np.clip((x - (px + 20)) / (panel_w - 40), 0.0, 1.0)
                val = sliders[i]["min"] + ratio * (sliders[i]["max"] - sliders[i]["min"])
                sliders[i]["val"] = int(round(val))
                break

    elif event == cv2.EVENT_MOUSEMOVE:
        ui_state.mouse_x = x
        ui_state.mouse_y = y
        if ui_state.is_dragging and ui_state.active_slider_idx != -1:
            i = ui_state.active_slider_idx
            ratio = np.clip((x - (px + 20)) / (panel_w - 40), 0.0, 1.0)
            val = sliders[i]["min"] + ratio * (sliders[i]["max"] - sliders[i]["min"])
            sliders[i]["val"] = int(round(val))

    elif event == cv2.EVENT_LBUTTONUP:
        ui_state.is_dragging = False
        ui_state.active_slider_idx = -1

def main():
    cam_idx = 4
    if len(sys.argv) > 1:
        try:
            cam_idx = int(sys.argv[1])
        except ValueError:
            pass

    print(f"[INFO] Opening camera index {cam_idx} for mask visualization...")
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {cam_idx}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win_name = "Cube Mask Visualizer (Left: Contour, Right: Overlay)"
    cv2.namedWindow(win_name)

    mouse_param = {"w_img": 1280}
    cv2.setMouseCallback(win_name, mouse_callback, param=mouse_param)

    print("[INFO] Adjust sliders to tune mask. Press [S] or click 'Save to Config' to save. ESC to exit.")

    while True:
        # Update CubeMasker class variables from sliders in real-time
        CubeMasker.white_s_max  = sliders[0]["val"]
        CubeMasker.white_v_min  = sliders[1]["val"]
        CubeMasker.pink_h_min   = sliders[2]["val"]
        CubeMasker.pink_s_min   = sliders[3]["val"]
        CubeMasker.pink_v_min   = sliders[4]["val"]
        CubeMasker.expand_ratio = sliders[5]["val"] / 100.0
        CubeMasker.proj_margin  = sliders[6]["val"]

        # Handle save request
        if ui_state.save_requested:
            save_mask_params()
            ui_state.save_flash_time = time.time()
            ui_state.save_requested = False

        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        h_orig, w_orig = frame.shape[:2]
        scale = 720.0 / h_orig
        w = int(w_orig * scale)
        frame = cv2.resize(frame, (w, 720), interpolation=cv2.INTER_CUBIC)
        h = 720

        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Get color-based mask (no rvec/tvec → pure HSV detection, no 3D clip)
        mask = CubeMasker.get_cube_mask(hsv, gray)

        # Colorize mask to purple overlay
        mask_bgr = np.zeros_like(frame)
        mask_bgr[mask > 0] = (255, 0, 255)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        display_frame = frame.copy()
        cv2.drawContours(display_frame, contours, -1, (255, 0, 255), 2, cv2.LINE_AA)

        # Merge mask overlay with opacity
        overlay = cv2.addWeighted(display_frame, 0.7, mask_bgr, 0.3, 0)

        # Combine side-by-side
        combined = np.hstack([display_frame, overlay])

        # Render control HUD
        draw_custom_hud(combined)

        mouse_param["w_img"] = combined.shape[1]
        cv2.imshow(win_name, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('s') or key == ord('S'):
            save_mask_params()
            ui_state.save_flash_time = time.time()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
