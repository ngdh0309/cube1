import cv2
import numpy as np
import time
import json
import os
import sys
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_draw
from tracker import CubeTracker
import pycuber as pc


CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

COLOR_MAP = {
    "White": (245, 245, 245),
    "Yellow": (0, 235, 235),
    "Red": (0, 0, 230),
    "Orange": (0, 120, 245),
    "Green": (0, 220, 0),
    "Blue": (230, 0, 0),
    "Unknown": (70, 70, 72)
}

# Global UI State and Slider Definitions
class UIState:
    def __init__(self):
        self.active_slider_idx = 0
        self.is_dragging = False
        self.button_pressed_time = 0.0
        self.save_requested = False
        self.panel_x = 1280
        self.camera_index = 4
        self.mouse_x = -1
        self.mouse_y = -1
        self.state = 0  # STATE_CALIBRATING
        # Debug feature point rendering toggles
        self.show_lk = True
        self.show_anchors = True
        self.show_outliers = True
        self.show_labels = True

ui_state = UIState()


sliders_info = [
    {
        "name": "Focal Length",
        "min": 400.0,
        "max": 1500.0,
        "val": 597.0,
        "unit": "px",
        "is_int": False
    },
    {
        "name": "Camera Tilt",
        "min": 0.0,
        "max": 90.0,
        "val": 61.0,
        "unit": "deg",
        "is_int": False
    },
    {
        "name": "Camera Height",
        "min": 50.0,
        "max": 500.0,
        "val": 189.0,
        "unit": "mm",
        "is_int": False
    },
    {
        "name": "Cube X",
        "min": -200.0,
        "max": 200.0,
        "val": 2.0,
        "unit": "mm",
        "is_int": False
    },
    {
        "name": "Cube Z",
        "min": 100.0,
        "max": 600.0,
        "val": 300.0,
        "unit": "mm",
        "is_int": False
    },
    {
        "name": "Cube Yaw",
        "min": -180.0,
        "max": 180.0,
        "val": -45.0,
        "unit": "deg",
        "is_int": False
    },
    {
        "name": "RANSAC Error",
        "min": 1.0,
        "max": 20.0,
        "val": 6.0,
        "unit": "px",
        "is_int": True
    }
]

def load_config():
    defaults = {
        "camera_index": 4,
        "focal_length_x10": 1970,
        "camera_tilt_x10": 610,
        "camera_height_x10": 1390,
        "cube_x_x10": 2020,
        "cube_z_x10": 2000,
        "cube_yaw_x10": 1350,
        "ransac_error": 6
    }
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r") as f:
                saved = json.load(f)
                for k in defaults.keys():
                    if k in saved:
                        defaults[k] = int(saved[k])
            print(f"[INFO] Loaded saved calibration from {CONFIG_PATH}")
        except Exception as e:
            print(f"[WARNING] Failed to load config.json: {e}")
    return defaults

def save_config(config_dict):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(config_dict, f, indent=4)
        print(f"[SUCCESS] Calibration saved to {CONFIG_PATH}")
    except Exception as e:
        print(f"[ERROR] Failed to save config.json: {e}")

def get_euler_angles(R):
    """
    Extracts Euler angles (Pitch, Yaw, Roll) in degrees from a rotation matrix R.
    """
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0
    return np.degrees(x), np.degrees(y), np.degrees(z)

def draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_length=6):
    """
    Draws a dashed line between pt1 and pt2.
    """
    p1 = np.array(pt1, dtype=np.float32)
    p2 = np.array(pt2, dtype=np.float32)
    dist = np.linalg.norm(p1 - p2)
    if dist < 1.0:
        return
    
    dir_vec = (p2 - p1) / dist
    num_dashes = int(dist / (dash_length * 2))
    
    for i in range(num_dashes + 1):
        start_dist = i * dash_length * 2
        end_dist = min(start_dist + dash_length, dist)
        
        sp = p1 + dir_vec * start_dist
        ep = p1 + dir_vec * end_dist
        
        cv2.line(
            img, 
            (int(sp[0]), int(sp[1])), 
            (int(ep[0]), int(ep[1])), 
            color, 
            thickness
        )

def draw_table_grid(img, R_cw, t_cw, camera_matrix):
    """
    Draws a perspective grid on the table surface (Y_w = 0) in world coordinates.
    """
    lines_w = []
    
    # 1. Parallel to Z axis (depth lines)
    for xw in range(-300, 301, 50):
        lines_w.append((np.array([xw, 0.0, 50.0]), np.array([xw, 0.0, 650.0])))
        
    # 2. Parallel to X axis (horizontal lines)
    for zw in range(50, 651, 50):
        lines_w.append((np.array([-300.0, 0.0, zw]), np.array([300.0, 0.0, zw])))
        
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    
    t_flat = t_cw.flatten()
    for p1_w, p2_w in lines_w:
        p1_c = R_cw.dot(p1_w) + t_flat
        p2_c = R_cw.dot(p2_w) + t_flat
        
        if p1_c[2] > 10.0 and p2_c[2] > 10.0:
            u1 = int((p1_c[0] * fx / p1_c[2]) + cx)
            v1 = int((p1_c[1] * fy / p1_c[2]) + cy)
            u2 = int((p2_c[0] * fx / p2_c[2]) + cx)
            v2 = int((p2_c[1] * fy / p2_c[2]) + cy)
            
            cv2.line(img, (u1, v1), (u2, v2), (70, 70, 70), 1, cv2.LINE_AA)

def draw_cube_net(canvas, panel_x, scanned_faces, scanned_colors, active_face_name, current_live_colors=None):
    COLOR_MAP_BGR = {
        "White": (240, 240, 240),
        "Yellow": (0, 235, 235),
        "Red": (0, 0, 230),
        "Orange": (0, 120, 245),
        "Green": (0, 220, 0),
        "Blue": (230, 0, 0),
        "Unknown": (70, 70, 72)
    }
    
    cx, cy = panel_x + 150, 210
    face_offsets = {
        "U": (0, -80),
        "D": (0, 80),
        "L": (-80, 0),
        "F": (0, 0),
        "R": (80, 0),
        "B": (160, 0)
    }
    
    face_indices = {
        "F": 0, "B": 1, "R": 2, "L": 3, "U": 4, "D": 5
    }
    
    if active_face_name is not None:
        cv2.putText(canvas, "CUBE STATE SCANNER", (panel_x + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Align face and press [ENTER] to lock", (panel_x + 20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "RECONSTRUCTED STATE", (panel_x + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Real-time tracking active", (panel_x + 20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    
    for f_name, (ox, oy) in face_offsets.items():
        fx_c = cx + ox
        fy_c = cy + oy
        
        is_active = (f_name == active_face_name)
        is_scanned = scanned_faces.get(f_name, False)
        
        border_color = (0, 255, 255) if is_active else ((0, 255, 0) if is_scanned else (80, 80, 80))
        border_thickness = 2 if (is_active or is_scanned) else 1
        
        cv2.rectangle(canvas, (fx_c - 38, fy_c - 38), (fx_c + 38, fy_c + 38), border_color, border_thickness, cv2.LINE_AA)
        cv2.putText(canvas, f_name, (fx_c - 5, fy_c - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.35, border_color, 1, cv2.LINE_AA)
        
        face_idx = face_indices[f_name]
        for r in range(3):
            for c in range(3):
                flat_idx = face_idx * 9 + r * 3 + c
                
                # If active but not scanned, preview current vision detection as slightly transparent/dotted
                if is_active and not is_scanned and current_live_colors is not None:
                    col_name = current_live_colors[flat_idx]
                else:
                    col_name = scanned_colors[flat_idx]
                    
                col_bgr = COLOR_MAP_BGR[col_name]
                
                sx1 = fx_c - 34 + c * 24
                sy1 = fy_c - 34 + r * 24
                sx2 = sx1 + 20
                sy2 = sy1 + 20
                
                cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), col_bgr, -1)
                
                # Active face indicator inner dot
                if is_active and not is_scanned and col_name != "Unknown":
                    cv2.circle(canvas, (sx1 + 10, sy1 + 10), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    
                cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (30, 30, 32), 1)

def get_active_face(rvec, tvec, tracker=None):
    face_normals = {
        "F": np.array([0, 0, 1], dtype=np.float32),
        "B": np.array([0, 0, -1], dtype=np.float32),
        "R": np.array([1, 0, 0], dtype=np.float32),
        "L": np.array([-1, 0, 0], dtype=np.float32),
        "U": np.array([0, 1, 0], dtype=np.float32),
        "D": np.array([0, -1, 0], dtype=np.float32)
    }
    
    # 각 면의 센터 스티커 인덱스와 표준 색상 스키마 매핑
    # U: 40 (White), D: 49 (Yellow), R: 22 (Red), L: 31 (Orange), F: 4 (Green), B: 13 (Blue)
    face_center_mapping = {
        "U": (40, "White"),
        "D": (49, "Yellow"),
        "R": (22, "Red"),
        "L": (31, "Orange"),
        "F": (4, "Green"),
        "B": (13, "Blue")
    }

    R, _ = cv2.Rodrigues(rvec)
    t_flat = tvec.flatten()
    look_vector = t_flat / np.linalg.norm(t_flat)
    
    best_face = None
    min_dot = float('inf')
    
    override_candidates = []
    
    for f_name, normal in face_normals.items():
        n_c = R.dot(normal)
        dot_val = np.dot(n_c, look_vector)
        if dot_val < min_dot:
            min_dot = dot_val
            best_face = f_name
            
        if tracker is not None and hasattr(tracker, 'current_frame_vision'):
            center_idx, expected_color = face_center_mapping[f_name]
            if 0 <= center_idx < len(tracker.current_frame_vision):
                detected_color = tracker.current_frame_vision[center_idx]
                if detected_color == expected_color and dot_val < -0.15:
                    override_candidates.append((dot_val, f_name))
                    
    if override_candidates:
        override_candidates.sort(key=lambda x: x[0])
        return override_candidates[0][1]
        
    return best_face

def align_cube_orientation(rvec, tracker):
    """
    락온 직후 F, R, U 면의 비전 색상을 분석하여
    3D 포즈의 rvec를 큐브의 실제 물리적 회전 방향에 맞게 자동 보정(Rotation Alignment)합니다.
    """
    if rvec is None or tracker is None:
        return rvec
        
    # 실제 비전으로 보이는 F, R, U면의 센터 색상 수집 (F: 4, R: 22, U: 40)
    color_F = tracker.sticker_colors[4]
    color_R = tracker.sticker_colors[22]
    color_U = tracker.sticker_colors[40]
    
    # 셋 중 하나라도 Unknown이면 보정 불가
    if "Unknown" in [color_F, color_R, color_U]:
        return rvec
        
    # 표준 큐브 면 법선 벡터 및 해당 면의 고유 색상 매핑
    std_normals = {
        "F": np.array([0, 0, 1], dtype=np.float32),
        "B": np.array([0, 0, -1], dtype=np.float32),
        "R": np.array([1, 0, 0], dtype=np.float32),
        "L": np.array([-1, 0, 0], dtype=np.float32),
        "U": np.array([0, 1, 0], dtype=np.float32),
        "D": np.array([0, -1, 0], dtype=np.float32)
    }
    
    std_colors = {
        "F": "Green",
        "B": "Blue",
        "R": "Red",
        "L": "Orange",
        "U": "White",
        "D": "Yellow"
    }

    # 24가지 고유 회전 행렬 생성
    R_x = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], dtype=np.float32)
    R_y = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)
    R_z = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float32)
    
    angles = [0, np.pi/2, np.pi, 3*np.pi/2]
    rot_mats = []
    for ax in angles:
        for ay in angles:
            for az in angles:
                R_candidate = R_x(ax) @ R_y(ay) @ R_z(az)
                if not any(np.allclose(uR, R_candidate, atol=1e-3) for uR in rot_mats):
                    rot_mats.append(R_candidate)
                    
    # 현재 기하학적 큐브 좌표계와 비전 색상을 대입하여 가장 매칭도가 높은 R_rot 탐색
    best_R_rot = None
    max_matches = -1
    
    for R_rot in rot_mats:
        rotated_F = R_rot @ std_normals["F"]
        rotated_R = R_rot @ std_normals["R"]
        rotated_U = R_rot @ std_normals["U"]
        
        expected_F = expected_R = expected_U = "Unknown"
        for name, norm in std_normals.items():
            if np.allclose(rotated_F, norm, atol=1e-3): expected_F = std_colors[name]
            if np.allclose(rotated_R, norm, atol=1e-3): expected_R = std_colors[name]
            if np.allclose(rotated_U, norm, atol=1e-3): expected_U = std_colors[name]
            
        matches = 0
        if expected_F == color_F: matches += 1
        if expected_R == color_R: matches += 1
        if expected_U == color_U: matches += 1
        
        if matches > max_matches:
            max_matches = matches
            best_R_rot = R_rot
            
    if best_R_rot is not None and max_matches == 3:
        R_curr, _ = cv2.Rodrigues(rvec)
        R_aligned = R_curr @ best_R_rot.T
        rvec_aligned, _ = cv2.Rodrigues(R_aligned)
        print(f"[ORIENTATION ALIGN] Successfully aligned 3D axes to match color orientation! (F={color_F}, R={color_R}, U={color_U})")
        return rvec_aligned
        
    return rvec

def build_pc_cube(our_flat_state):
    our_face_order = ['F', 'B', 'R', 'L', 'U', 'D']
    pyc_face_order = ['L', 'U', 'F', 'D', 'R', 'B']
    
    faces_data = {}
    for i, face_name in enumerate(our_face_order):
        faces_data[face_name] = our_flat_state[i*9 : (i+1)*9]
        
    pyc_flat = []
    for face_name in pyc_face_order:
        pyc_flat.extend(faces_data[face_name])
        
    pyc_flat_lower = [c.lower() for c in pyc_flat]
    cubies = pc.array_to_cubies(pyc_flat_lower)
    return pc.Cube(cubies)

POSSIBLE_MOVES = [
    "U", "U'", "U2",
    "D", "D'", "D2",
    "R", "R'", "R2",
    "L", "L'", "L2",
    "F", "F'", "F2",
    "B", "B'", "B2"
]

def cube_to_flat_state(cube):
    COLOR_MAP_PC = {
        "white": "White",
        "yellow": "Yellow",
        "red": "Red",
        "orange": "Orange",
        "green": "Green",
        "blue": "Blue"
    }
    FACE_MAP_PC = {0: "F", 1: "B", 2: "R", 3: "L", 4: "U", 5: "D"}
    state = ["Unknown"] * 54
    idx = 0
    for face_idx in range(6):
        face_name = FACE_MAP_PC[face_idx]
        pyc_face = cube.get_face(face_name)
        for r in range(3):
            for c in range(3):
                sq = pyc_face[r][c]
                state[idx] = COLOR_MAP_PC.get(sq.colour, "Unknown")
                idx += 1
    return state

def calculate_match_score(predicted_flat, detected_flat):
    matches = 0
    total_visible = 0
    for idx in range(54):
        det_color = detected_flat[idx]
        if det_color != "Unknown":
            total_visible += 1
            if predicted_flat[idx] == det_color:
                matches += 1
                
    if total_visible == 0:
        return 0.0
    return float(matches) / total_visible

def predict_move(previous_cube, detected_flat):
    best_move = None
    best_score = -1.0
    scores = {}
    
    for move in POSSIBLE_MOVES:
        candidate_cube = previous_cube.copy()
        candidate_cube.perform_step(move)
        
        candidate_flat = cube_to_flat_state(candidate_cube)
        score = calculate_match_score(candidate_flat, detected_flat)
        scores[move] = score
        
        if score > best_score:
            best_score = score
            best_move = move
            
    return best_move, best_score, scores


def get_ratio(slider):
    return (slider["val"] - slider["min"]) / (slider["max"] - slider["min"])

def set_val_from_ratio(slider, ratio):
    val = slider["min"] + ratio * (slider["max"] - slider["min"])
    if slider["is_int"]:
        slider["val"] = int(round(val))
    else:
        slider["val"] = round(val, 1)

def mouse_callback(event, x, y, flags, param):
    global sliders_info, ui_state

    # Coordinates inside control panel (x >= ui_state.panel_x)
    panel_x = ui_state.panel_x
    if x < panel_x:
        if event == cv2.EVENT_MOUSEMOVE:
            ui_state.mouse_x = x
            ui_state.mouse_y = y
        return

    # Mouse leaves the video feed area when hovering over the panel
    if event == cv2.EVENT_MOUSEMOVE:
        ui_state.mouse_x = -1
        ui_state.mouse_y = -1

    if event == cv2.EVENT_LBUTTONDOWN:
        # --- Debug Feature Toggle Checkboxes (Y=330~420 in panel) ---
        # 2x2 grid: row0=(Y330~360), row1=(Y375~405)
        # col0=(panel_x+20~180), col1=(panel_x+200~360)
        cb_defs = [
            ("show_lk",       panel_x + 20,  330, panel_x + 180, 360),
            ("show_anchors",  panel_x + 200, 330, panel_x + 360, 360),
            ("show_outliers", panel_x + 20,  375, panel_x + 180, 405),
            ("show_labels",   panel_x + 200, 375, panel_x + 360, 405),
        ]
        for attr, x1, y1, x2, y2 in cb_defs:
            if x1 <= x <= x2 and y1 <= y <= y2:
                setattr(ui_state, attr, not getattr(ui_state, attr))
                return

        if ui_state.state != 0:  # Only allow button/slider drags in STATE_CALIBRATING (0)
            return

        # Check Save Defaults button click
        # Button region: x in [1340, 1600], y in [560, 610]
        if panel_x + 60 <= x <= panel_x + 320 and 560 <= y <= 610:
            ui_state.button_pressed_time = time.time()
            ui_state.save_requested = True
            return


        # Check slider click
        for i in range(7):
            y_center = 80 + i * 65
            if y_center - 20 <= y <= y_center + 20:
                ui_state.active_slider_idx = i
                ui_state.is_dragging = True
                ratio = np.clip((x - (panel_x + 40)) / 300.0, 0.0, 1.0)
                set_val_from_ratio(sliders_info[i], ratio)
                break

    elif event == cv2.EVENT_MOUSEMOVE:
        if ui_state.is_dragging:
            i = ui_state.active_slider_idx
            ratio = np.clip((x - (panel_x + 40)) / 300.0, 0.0, 1.0)
            set_val_from_ratio(sliders_info[i], ratio)

    elif event == cv2.EVENT_LBUTTONUP:
        ui_state.is_dragging = False

    elif event == cv2.EVENT_MOUSEWHEEL:
        if ui_state.state != 0:
            return
        # flags > 0 is scroll up, flags < 0 is scroll down
        idx = ui_state.active_slider_idx
        slider = sliders_info[idx]
        step = 1.0 if idx == 6 else 0.1
        if flags > 0:
            slider["val"] = np.clip(slider["val"] + step, slider["min"], slider["max"])
        else:
            slider["val"] = np.clip(slider["val"] - step, slider["min"], slider["max"])
        if slider["is_int"]:
            slider["val"] = int(slider["val"])
        else:
            slider["val"] = round(slider["val"], 1)

def main():
    # Load calibration config and populate slider values
    cfg = load_config()
    
    # Check CLI overrides for camera index
    pref_idx = None
    if len(sys.argv) > 1:
        try:
            pref_idx = int(sys.argv[1])
            print(f"[INFO] Command line camera override: index {pref_idx}")
        except ValueError:
            print(f"[WARNING] Invalid camera index argument: '{sys.argv[1]}'. Using config index.")

    # Initialize Camera Capture
    cap = None
    cfg_idx = cfg.get("camera_index", 4)
    
    # Sequence of indices to search: preferred CLI index first, then saved config index, then others
    search_indices = []
    if pref_idx is not None:
        search_indices.append(pref_idx)
    search_indices.append(cfg_idx)
    search_indices.extend([4, 3, 0, 1, 2])
    
    # Deduplicate search_indices keeping order
    seen = set()
    cam_indices = [x for x in search_indices if not (x in seen or seen.add(x))]
    
    active_idx = 4
    for cam_idx in cam_indices:
        print(f"[INFO] Testing camera index {cam_idx}...")
        cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"[PASS] Successfully opened camera index {cam_idx}.")
                active_idx = cam_idx
                break
            cap.release()
            cap = None
            
    if cap is None:
        print("[ERROR] No working camera found. Exiting.")
        return

    ui_state.camera_index = active_idx

    # Try setting high resolution; frame will be normalized to 1280x720 in the loop
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    
    # Populate slider values from the loaded config
    sliders_info[0]["val"] = (cfg["focal_length_x10"] / 10.0) + 400.0
    sliders_info[1]["val"] = (cfg["camera_tilt_x10"] / 10.0)
    sliders_info[2]["val"] = (cfg["camera_height_x10"] / 10.0) + 50.0
    sliders_info[3]["val"] = (cfg["cube_x_x10"] / 10.0) - 200.0
    sliders_info[4]["val"] = (cfg["cube_z_x10"] / 10.0) + 100.0
    sliders_info[5]["val"] = (cfg["cube_yaw_x10"] / 10.0) - 180.0
    sliders_info[6]["val"] = float(cfg["ransac_error"])

    # Read a test frame to determine the camera's native aspect ratio scaled to height 720
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        print("[ERROR] Could not read from camera. Exiting.")
        return
    h_orig, w_orig = test_frame.shape[:2]
    scale_factor = 720.0 / h_orig
    W_v = int(w_orig * scale_factor)

    # Setup consolidated window with correct aspect ratio
    cv2.namedWindow("Rigid 3D Cube Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Rigid 3D Cube Tracker", W_v + 380, 720)
    cv2.moveWindow("Rigid 3D Cube Tracker", 100, 100)
    cv2.setMouseCallback("Rigid 3D Cube Tracker", mouse_callback)
    
    # 3D Coordinate system axes
    axis_len = 40.0
    axes_3d = np.array([
        [0, 0, 0],
        [axis_len, 0, 0],
        [0, axis_len, 0],
        [0, 0, axis_len]
    ], dtype=np.float32)
    
    # Initialize MediaPipe Hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize Tracker
    tracker = CubeTracker(cube_size_mm=56.0)
    
    # State machine
    STATE_CALIBRATING = 0
    STATE_SCANNING = 1
    STATE_TRACKING = 2
    ui_state.state = STATE_CALIBRATING
    
    # Scanner states
    scanned_faces = {f: False for f in ["F", "B", "R", "L", "U", "D"]}
    scanned_colors = ["Unknown"] * 54
    active_face_name = None
    
    # Virtual cube tracking
    virtual_cube = None
    temp_move_count = 0
    temp_best_move = None
    
    tracking_failure_count = 0   # consecutive tracking failures before reset
    
    # FPS measurement
    prev_time = time.time()
    
    print("[INFO] Starting loop. Adjust guide via Control Panel or arrow/WASD keys. Space=Lock, ESC=Exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARNING] Frame capture failed.")
            continue
            
        # Normalize camera input while preserving aspect ratio
        h_orig, w_orig = frame.shape[:2]
        scale_factor = 720.0 / h_orig
        w = int(w_orig * scale_factor)
        frame = cv2.resize(frame, (w, 720), interpolation=cv2.INTER_CUBIC)
        h = 720
        ui_state.panel_x = w
        
        curr_time = time.time()
        dt = curr_time - prev_time
        fps = 1.0 / dt if dt > 0.0 else 60.0
        prev_time = curr_time
        
        display_frame = frame.copy()
        
        # Process Hand Tracking
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_results = hands.process(rgb_frame)
        
        hand_landmarks_2d = None
        if hand_results.multi_hand_landmarks:
            hand_landmarks_2d = []
            for hand_lms in hand_results.multi_hand_landmarks:
                for lm in hand_lms.landmark:
                    cx_lm = int(lm.x * w)
                    cy_lm = int(lm.y * h)
                    hand_landmarks_2d.append((cx_lm, cy_lm))
                
                # Draw 2D skeleton overlay on display_frame for each hand
                mp_draw.draw_landmarks(display_frame, hand_lms, mp_hands.HAND_CONNECTIONS)
        
        # Read parameters from UI sliders list
        f_val = sliders_info[0]["val"]
        tilt_deg = sliders_info[1]["val"]
        height_val = sliders_info[2]["val"]
        tx_val = sliders_info[3]["val"]
        tz_val = sliders_info[4]["val"]
        yaw_val = sliders_info[5]["val"]
        ransac_err = sliders_info[6]["val"]
        
        # Save config if requested by mouse click callback
        if ui_state.save_requested:
            current_cfg = {
                "camera_index": ui_state.camera_index,
                "focal_length_x10": int((sliders_info[0]["val"] - 400.0) * 10),
                "camera_tilt_x10": int(sliders_info[1]["val"] * 10),
                "camera_height_x10": int((sliders_info[2]["val"] - 50.0) * 10),
                "cube_x_x10": int((sliders_info[3]["val"] + 200.0) * 10),
                "cube_z_x10": int((sliders_info[4]["val"] - 100.0) * 10),
                "cube_yaw_x10": int((sliders_info[5]["val"] + 180.0) * 10),
                "ransac_error": int(sliders_info[6]["val"])
            }
            save_config(current_cfg)
            ui_state.save_requested = False
            
        # Re-initialize camera matrix dynamically
        camera_matrix = np.array([
            [float(f_val), 0.0, float(w / 2.0)],
            [0.0, float(f_val), float(h / 2.0)],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        dist_coeffs = np.zeros((4, 1), dtype=np.float32)
        
        # Calculate camera orientation and position (World-to-Camera)
        tilt_rad = np.radians(90.0 - tilt_deg)
        cos_t = np.cos(tilt_rad)
        sin_t = np.sin(tilt_rad)
        
        R_cw = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cos_t, -sin_t],
            [0.0, sin_t, cos_t]
        ], dtype=np.float32)
        
        H = float(height_val)
        t_cw = np.array([0.0, H * cos_t, H * sin_t], dtype=np.float32).reshape(3, 1)
        
        # Cube pose on desk (Y_w = -28.0)
        t_wl = np.array([float(tx_val), -28.0, float(tz_val)], dtype=np.float32).reshape(3, 1)
        
        yaw_rad = np.radians(yaw_val)
        cos_y = np.cos(yaw_rad)
        sin_y = np.sin(yaw_rad)
        R_wl = np.array([
            [cos_y, 0.0, sin_y],
            [0.0, 1.0, 0.0],
            [-sin_y, 0.0, cos_y]
        ], dtype=np.float32)
        
        R_cl = R_cw @ R_wl
        t_cl = R_cw @ t_wl + t_cw
        
        rvec_calib, _ = cv2.Rodrigues(R_cl)
        tvec_calib = t_cl.copy()
        
        # 3. Render HUD Overlay on display_frame
        hud_w = 400
        hud_h = 245 if (ui_state.state == STATE_CALIBRATING) else 145
        
        hud_bg = display_frame.copy()
        cv2.rectangle(hud_bg, (15, 15), (hud_w, hud_h), (0, 0, 0), -1)
        cv2.addWeighted(hud_bg, 0.6, display_frame, 0.4, 0, display_frame)
        cv2.rectangle(display_frame, (15, 15), (hud_w, hud_h), (120, 120, 120), 1)
        
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Generate Widescreen Dashboard canvas
        canvas = np.zeros((720, w + 380, 3), dtype=np.uint8)
        
        if ui_state.state == STATE_CALIBRATING:
            cv2.putText(display_frame, "STATE: AUTO-ALIGNING", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(display_frame, "Align cube in center of camera", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
            
            # Draw center alignment helper target ring
            cx_c, cy_c = w // 2, h // 2
            cv2.circle(display_frame, (cx_c, cy_c), 120, (50, 50, 50), 2, cv2.LINE_AA)
            cv2.circle(display_frame, (cx_c, cy_c), 10, (0, 255, 255), -1, cv2.LINE_AA)
            
            # Setup tracker parameters dynamically for initialization
            tracker.camera_matrix = camera_matrix
            tracker.dist_coeffs = dist_coeffs
            
            hsv_temp = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            gray_temp = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Try to auto-fit pose
            auto_success, rvec_auto, tvec_auto = tracker.autofit_pose(hsv_temp, gray_temp, hand_landmarks_2d=hand_landmarks_2d)
            
            if auto_success:
                cv2.putText(display_frame, "LOCKING ON...", (25, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1, cv2.LINE_AA)
                
                # Project auto-fit guide to show user it's tracking
                proj_pts, _ = cv2.projectPoints(tracker.vertices_3d, rvec_auto, tvec_auto, camera_matrix, dist_coeffs)
                proj_pts = proj_pts.reshape(-1, 2).astype(np.int32)
                
                # Draw guide wireframe (Orange during lock-on attempt)
                for edge in tracker.edges:
                    p1 = tuple(proj_pts[edge[0]])
                    p2 = tuple(proj_pts[edge[1]])
                    cv2.line(display_frame, p1, p2, (0, 128, 255), 2, cv2.LINE_AA)
                
                # Attempt to initialize tracking features
                success = tracker.init_tracking(frame, rvec_auto, tvec_auto, camera_matrix, dist_coeffs, hand_landmarks_2d=hand_landmarks_2d)
                if success:
                    # Orientation Auto-Alignment: 3D 기하학적 축을 큐브의 실제 비전 색상에 맞춰 회전 보정
                    rvec_aligned = align_cube_orientation(tracker.rvec, tracker)
                    tracker.rvec = rvec_aligned

                    print(f"[SUCCESS] Auto-locked and tracking initialized with {len(tracker.active_pts_3d)} features!")
                    ui_state.state = STATE_SCANNING
                    scanned_faces = {f: False for f in ["F", "B", "R", "L", "U", "D"]}
                    scanned_colors = ["Unknown"] * 54
                    virtual_cube = None
                    temp_move_count = 0
                    temp_best_move = None
            else:
                cv2.putText(display_frame, "NO CUBE DETECTED", (25, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                
                # Render detected mask outline (if any) to help user debug HSV mapping
                contours_temp, _ = cv2.findContours(tracker.cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours_temp:
                    cv2.drawContours(display_frame, contours_temp, -1, (255, 0, 255), 1, cv2.LINE_AA)

            
        elif ui_state.state in [STATE_SCANNING, STATE_TRACKING]:
            # Run tracker
            success, rvec, tvec, tracked_2d = tracker.track(frame, ransac_error=float(ransac_err), hand_landmarks_2d=hand_landmarks_2d)
            
            is_recovering = False
            if not success:
                tracking_failure_count += 1
                if tracking_failure_count >= 25:
                    print(f"[WARNING] Tracking lost ({tracking_failure_count} frames)! Resetting to Calibration.")
                    ui_state.state = STATE_CALIBRATING
                    tracking_failure_count = 0
                else:
                    rvec = tracker.rvec
                    tvec = tracker.tvec
                    tracked_2d = tracker.active_pts_2d if hasattr(tracker, 'active_pts_2d') else np.array([])
                    success = True
                    is_recovering = True
            else:
                tracking_failure_count = 0

            if success:
                if ui_state.state == STATE_SCANNING:
                    cv2.putText(display_frame, "STATE: SCANNING 6 FACES", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
                else:
                    if is_recovering:
                        cv2.putText(display_frame, f"RECOVERING... ({tracking_failure_count}/25)", (25, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
                    else:
                        cv2.putText(display_frame, "STATE: TRACKING ACTIVE", (25, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                
                cv2.putText(display_frame, f"Features: {len(tracked_2d)} active", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                
                # Calculate active face facing the camera
                active_face_name = get_active_face(rvec, tvec, tracker)
                cv2.putText(display_frame, f"Active Face: {active_face_name}", (25, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

                # Predict move if in TRACKING mode
                if ui_state.state == STATE_TRACKING:
                    current_vision = tracker.current_frame_vision
                    current_flat = cube_to_flat_state(virtual_cube)
                    no_move_score = calculate_match_score(current_flat, current_vision)
                    
                    best_move, best_score, _ = predict_move(virtual_cube, current_vision)
                    
                    cv2.putText(display_frame, f"Match: {no_move_score:.2f} | Best: {best_move} ({best_score:.2f})", (25, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
                    
                    # Decoupled move trigger threshold
                    if best_score >= 0.82 and (best_score - no_move_score) >= 0.15:
                        if best_move == temp_best_move:
                            temp_move_count += 1
                            if temp_move_count >= 6:
                                print(f"[MOVE TRIGGER] Detected move: {best_move} (confidence: {best_score:.2f})")
                                virtual_cube.perform_step(best_move)
                                temp_move_count = 0
                                temp_best_move = None
                        else:
                            temp_best_move = best_move
                            temp_move_count = 1
                    else:
                        temp_move_count = 0
                        temp_best_move = None
                        
                    # Sync tracker sticker colors to reconstructed cube colors for rendering
                    tracker.sticker_colors = cube_to_flat_state(virtual_cube)
                else:
                    # In scanning mode, just display current raw translation vector
                    tx, ty, tz = tvec.flatten()
                    cv2.putText(display_frame, f"Tvec (mm): X={tx:.1f}, Y={ty:.1f}, Z={tz:.1f}", (25, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

                # Project active tracking corners & cells
                proj_pts, _ = cv2.projectPoints(tracker.vertices_3d, rvec, tvec, camera_matrix, dist_coeffs)
                proj_pts = proj_pts.reshape(-1, 2).astype(np.int32)
                
                proj_grid, _ = cv2.projectPoints(tracker.grid_pts_3d, rvec, tvec, camera_matrix, dist_coeffs)
                proj_grid = proj_grid.reshape(-1, 2).astype(np.int32)
                
                # Draw sticker colors on main frame with transparency
                overlay = display_frame.copy()
                has_overlay = False
                
                R_cl, _ = cv2.Rodrigues(rvec)
                t_flat = tvec.flatten()
                look_vector = t_flat / np.linalg.norm(t_flat)
                
                for i, stk in enumerate(tracker.stickers_3d):
                    n_c = R_cl.dot(stk["normal"])
                    if np.dot(n_c, look_vector) < 0.15: # facing camera
                        proj_stk_pts, _ = cv2.projectPoints(stk["corners"], rvec, tvec, camera_matrix, dist_coeffs)
                        proj_stk_pts = proj_stk_pts.reshape(4, 2).astype(np.int32)
                        
                        col_name = tracker.sticker_colors[i]
                        if col_name != "Unknown":
                            cv2.fillPoly(overlay, [proj_stk_pts], COLOR_MAP[col_name])
                            has_overlay = True
                
                if has_overlay:
                    cv2.addWeighted(overlay, 0.4, display_frame, 0.6, 0, display_frame)
                
                # Draw outer wireframe
                for edge in tracker.edges:
                    p1 = tuple(proj_pts[edge[0]])
                    p2 = tuple(proj_pts[edge[1]])
                    cv2.line(display_frame, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)
                    
                # Draw 3x3 internal cell grids
                for i in range(24):
                    p1 = tuple(proj_grid[2 * i])
                    p2 = tuple(proj_grid[2 * i + 1])
                    cv2.line(display_frame, p1, p2, (0, 200, 0), 1, cv2.LINE_AA)
                    
                # Draw 3D Axes
                proj_axes, _ = cv2.projectPoints(axes_3d, rvec, tvec, camera_matrix, dist_coeffs)
                proj_axes = proj_axes.reshape(-1, 2).astype(np.int32)
                origin = tuple(proj_axes[0])
                cv2.line(display_frame, origin, tuple(proj_axes[1]), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(display_frame, origin, tuple(proj_axes[2]), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.line(display_frame, origin, tuple(proj_axes[3]), (255, 0, 0), 2, cv2.LINE_AA)
                
                # Draw active features with per-type color and optional labels
                if hasattr(tracker, 'debug_pts') and tracker.debug_pts:
                    TYPE_COLOR = {
                        "LK":      (0, 230, 0),      # Green
                        "Anchor":  (255, 200, 0),    # Cyan
                        "Outlier": (0, 0, 220),      # Red
                    }
                    for dp in tracker.debug_pts:
                        pt_type = dp["type"]
                        pt2d    = dp["pt2d"]
                        label   = dp["label"]

                        # Type visibility toggle
                        if pt_type == "LK"      and not ui_state.show_lk:      continue
                        if pt_type == "Anchor"  and not ui_state.show_anchors:  continue
                        if pt_type == "Outlier" and not ui_state.show_outliers: continue

                        dot_color = TYPE_COLOR.get(pt_type, (128, 128, 128))
                        radius    = 5 if pt_type == "Anchor" else 4
                        cv2.circle(display_frame, pt2d, radius, dot_color, -1, cv2.LINE_AA)
                        cv2.circle(display_frame, pt2d, radius + 1, (0, 0, 0), 1, cv2.LINE_AA)

                        if ui_state.show_labels and label != "?":
                            cv2.putText(
                                display_frame, label,
                                (pt2d[0] + 7, pt2d[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                                dot_color, 1, cv2.LINE_AA
                            )
                else:
                    # Fallback: plain green dots (before first track)
                    for pt in tracked_2d:
                        x_f, y_f = int(pt[0]), int(pt[1])
                        cv2.circle(display_frame, (x_f, y_f), 4, (0, 255, 0), -1, cv2.LINE_AA)
                        cv2.circle(display_frame, (x_f, y_f), 5, (0, 0, 0), 1, cv2.LINE_AA)

                # Draw purple boundary of the active cube mask
                if hasattr(tracker, 'cube_mask') and tracker.cube_mask is not None:
                    contours, _ = cv2.findContours(tracker.cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(display_frame, contours, -1, (255, 0, 255), 1, cv2.LINE_AA)


                # --- Draw 3D Hand Preview on Canvas ---
                box_x1 = w + 40
                box_y1 = 400
                box_x2 = w + 340
                box_y2 = 700
                box_size = 300
                
                # Render 3D preview background on canvas (X: w + 40 to w + 340, Y: 400 to 700)
                cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (20, 20, 22), -1)
                cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (80, 80, 80), 1, cv2.LINE_AA)
                cv2.putText(canvas, "3D HAND PREVIEW", (box_x1 + 10, box_y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                
                # Target Preview camera matrix
                fx_p = fy_p = box_size * 1.5
                cx_p = box_x1 + (box_size / 2.0)
                cy_p = box_y1 + (box_size / 2.0) + 10.0
                K_prev = np.array([
                    [fx_p, 0.0, cx_p],
                    [0.0, fy_p, cy_p],
                    [0.0, 0.0, 1.0]
                ], dtype=np.float32)
                
                tvec_prev = np.array([0.0, 0.0, 220.0], dtype=np.float32).reshape(3, 1)
                
                # Compute fixed camera angle matching alignment guide: Tilt (pitch) = 25 deg, Yaw = -45 deg
                pitch_rad = np.radians(25.0)
                yaw_rad = np.radians(-45.0)
                R_yaw = np.array([
                    [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
                    [0, 1, 0],
                    [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
                ], dtype=np.float32)
                R_pitch = np.array([
                    [1, 0, 0],
                    [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
                    [0, np.sin(pitch_rad), np.cos(pitch_rad)]
                ], dtype=np.float32)
                R_prev = R_pitch @ R_yaw
                rvec_prev, _ = cv2.Rodrigues(R_prev)
                
                preview_queue = []
                
                if hand_results.multi_hand_world_landmarks:
                    for hand_idx, world_lms in enumerate(hand_results.multi_hand_world_landmarks):
                        handedness_label = hand_results.multi_handedness[hand_idx].classification[0].label
                        x_offset = -60.0 if handedness_label == "Left" else 60.0
                        hand_local_offset = np.array([x_offset, 20.0, 0.0])
                        
                        wrist_raw = np.array([world_lms.landmark[0].x, world_lms.landmark[0].y, world_lms.landmark[0].z])
                        
                        hand_pts_local = []
                        for lm in world_lms.landmark:
                            pt = np.array([lm.x, -lm.y, lm.z])
                            pt_mm = (pt - np.array([wrist_raw[0], -wrist_raw[1], wrist_raw[2]])) * 1000.0 + hand_local_offset
                            hand_pts_local.append(pt_mm)
                        hand_pts_local = np.array(hand_pts_local, dtype=np.float32)
                        
                        HAND_CONNECTIONS = [
                            (0, 1), (1, 2), (2, 3), (3, 4),
                            (0, 5), (5, 6), (6, 7), (7, 8),
                            (5, 9), (9, 10), (10, 11), (11, 12),
                            (9, 13), (13, 14), (14, 15), (15, 16),
                            (13, 17), (17, 18), (18, 19), (19, 20),
                            (0, 17)
                        ]
                        
                        for p1, p2 in HAND_CONNECTIONS:
                            c1 = R_prev.dot(hand_pts_local[p1]) + tvec_prev.flatten()
                            c2 = R_prev.dot(hand_pts_local[p2]) + tvec_prev.flatten()
                            preview_queue.append({
                                "type": "bone",
                                "p1": hand_pts_local[p1],
                                "p2": hand_pts_local[p2],
                                "color": (255, 255, 0) if handedness_label == "Left" else (0, 255, 100),
                                "depth_val": (c1[2] + c2[2]) / 2.0
                            })
                            
                        for j_idx, pt in enumerate(hand_pts_local):
                            c = R_prev.dot(pt) + tvec_prev.flatten()
                            preview_queue.append({
                                "type": "joint",
                                "coord": pt,
                                "color": (255, 0, 255) if handedness_label == "Left" else (255, 128, 0),
                                "depth_val": c[2]
                            })
                            
                preview_queue.sort(key=lambda x: x["depth_val"], reverse=True)
                
                for item in preview_queue:
                    if item["type"] == "bone":
                        proj_pts, _ = cv2.projectPoints(np.array([item["p1"], item["p2"]]), rvec_prev, tvec_prev, K_prev, dist_coeffs)
                        proj_pts = proj_pts.reshape(2, 2).astype(np.int32)
                        thick = max(1, int(400.0 / float(item["depth_val"])))
                        cv2.line(canvas, tuple(proj_pts[0]), tuple(proj_pts[1]), item["color"], thick, cv2.LINE_AA)
                        
                    elif item["type"] == "joint":
                        proj_pt, _ = cv2.projectPoints(np.array([item["coord"]]), rvec_prev, tvec_prev, K_prev, dist_coeffs)
                        proj_pt = proj_pt.reshape(2).astype(np.int32)
                        rad = max(2, int(350.0 / float(item["depth_val"])))
                        cv2.circle(canvas, tuple(proj_pt), rad, item["color"], -1, cv2.LINE_AA)
                        cv2.circle(canvas, tuple(proj_pt), rad + 1, (30, 30, 32), 1, cv2.LINE_AA)

                # Draw reference coordinate axes in target preview
                proj_axes_p, _ = cv2.projectPoints(axes_3d, rvec_prev, tvec_prev, K_prev, dist_coeffs)
                proj_axes_p = proj_axes_p.reshape(-1, 2).astype(np.int32)
                origin_p = tuple(proj_axes_p[0])
                cv2.line(canvas, origin_p, tuple(proj_axes_p[1]), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(canvas, origin_p, tuple(proj_axes_p[2]), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.line(canvas, origin_p, tuple(proj_axes_p[3]), (255, 0, 0), 2, cv2.LINE_AA)

        # --- 5. Interactive Debugging & Real-Time Hover HUD ---
        # Detect if mouse is hovering over a sticker in the active feed
        mx, my = ui_state.mouse_x, ui_state.mouse_y
        if mx >= 0 and my >= 0:
            hsv_feed = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            tracker.camera_matrix = camera_matrix
            tracker.dist_coeffs = dist_coeffs
            
            # Determine which rotation pose to use for mouse lookup
            rv_lookup, tv_lookup = None, None
            if ui_state.state in [STATE_SCANNING, STATE_TRACKING] and tracker.rvec is not None:
                rv_lookup, tv_lookup = tracker.rvec, tracker.tvec
            elif 'tvec_auto' in locals() and tvec_auto is not None:
                rv_lookup, tv_lookup = rvec_auto, tvec_auto
                
            hovered_det = None
            if rv_lookup is not None:
                R_cl, _ = cv2.Rodrigues(rv_lookup)
                t_flat = tv_lookup.flatten()
                look_vector = t_flat / np.linalg.norm(t_flat)
                
                centers_3d = np.array([stk["center"] for stk in tracker.stickers_3d], dtype=np.float32)
                proj_centers, _ = cv2.projectPoints(centers_3d, rv_lookup, tv_lookup, tracker.camera_matrix, tracker.dist_coeffs)
                proj_centers = proj_centers.reshape(-1, 2)
                
                for i, stk in enumerate(tracker.stickers_3d):
                    n_c = R_cl.dot(stk["normal"])
                    # We only diagnostics faces that are visible (facing the camera)
                    if np.dot(n_c, look_vector) < 0.15:
                        proj_corners, _ = cv2.projectPoints(stk["corners"], rv_lookup, tv_lookup, tracker.camera_matrix, tracker.dist_coeffs)
                        proj_corners = proj_corners.reshape(4, 2)
                        
                        # Check if mouse is inside this sticker's projected quad
                        dist = cv2.pointPolygonTest(proj_corners.astype(np.int32), (float(mx), float(my)), False)
                        if dist >= 0:
                            # Re-sample HSV on the fly for debugging
                            cx_s, cy_s = int(round(proj_centers[i][0])), int(round(proj_centers[i][1]))
                            sample_pts = [(cx_s, cy_s)]
                            for pt in proj_corners:
                                sx = int(round(cx_s + 0.35 * (pt[0] - cx_s)))
                                sy = int(round(cy_s + 0.35 * (pt[1] - cy_s)))
                                sample_pts.append((np.clip(sx, 0, w - 1), np.clip(sy, 0, h - 1)))
                                
                            hsv_samples = []
                            color_samples = []
                            for sx, sy in sample_pts:
                                y1, y2 = max(0, sy-2), min(h, sy+3)
                                x1, x2 = max(0, sx-2), min(w, sx+3)
                                patch = hsv_feed[y1:y2, x1:x2]
                                if patch.size > 0:
                                    mean_hsv = np.median(patch.reshape(-1, 3), axis=0)
                                    ch, cs, cv_val = mean_hsv[0], mean_hsv[1], mean_hsv[2]
                                    hsv_samples.append((ch, cs, cv_val))
                                    color_samples.append(tracker.classify_hsv_color(ch, cs, cv_val, sticker_idx=i))
                                else:
                                    hsv_samples.append((0, 0, 0))
                                    color_samples.append("Unknown")
                                    
                            hovered_det = {
                                "color": tracker.sticker_colors[i],
                                "sample_pts": sample_pts,
                                "hsv_samples": hsv_samples,
                                "color_samples": color_samples,
                                "contour": proj_corners.astype(np.int32)
                            }
                            
                            # Draw a magenta polygon for the hovered sticker
                            cv2.polylines(display_frame, [proj_corners.astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
                            break
            if hovered_det is not None:
                panel_w, panel_h = 240, 160
                px = mx + 20 if mx + 20 + panel_w < w else mx - 20 - panel_w
                py = my + 20 if my + 20 + panel_h < h else my - 20 - panel_h
                px, py = max(5, px), max(5, py)
                
                hud_sub = display_frame[py:py+panel_h, px:px+panel_w].copy()
                hud_bg = np.zeros_like(hud_sub)
                cv2.rectangle(hud_bg, (0, 0), (panel_w, panel_h), (15, 15, 18), -1)
                cv2.addWeighted(hud_sub, 0.3, hud_bg, 0.7, 0, display_frame[py:py+panel_h, px:px+panel_w])
                cv2.rectangle(display_frame, (px, py), (px + panel_w, py + panel_h), (255, 0, 255), 1, cv2.LINE_AA)
                
                cv2.putText(display_frame, "STICKER DIAGNOSTICS", (px + 10, py + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(display_frame, f"Final Class: {hovered_det['color']}", (px + 10, py + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                
                h_vals = hovered_det["hsv_samples"]
                c_vals = hovered_det["color_samples"]
                labels = ["Center", "Corner 1", "Corner 2", "Corner 3", "Corner 4"]
                
                for idx in range(5):
                    ch, cs, cv_val = h_vals[idx]
                    col_str = c_vals[idx]
                    y_t = py + 65 + idx * 18
                    text_str = f"{labels[idx]}: H={int(ch)} S={int(cs)} V={int(cv_val)} ({col_str})"
                    txt_color = (0, 255, 255) if idx == 0 else (200, 200, 200)
                    cv2.putText(display_frame, text_str, (px + 10, y_t), cv2.FONT_HERSHEY_SIMPLEX, 0.36, txt_color, 1, cv2.LINE_AA)

        # Copy video feed to left of canvas
        canvas[0:720, 0:w] = display_frame
        
        # Draw control panel on the right (380x720)
        panel_x = w
        cv2.rectangle(canvas, (panel_x, 0), (panel_x + 380, 720), (30, 30, 32), -1)
        cv2.line(canvas, (panel_x, 0), (panel_x, 720), (50, 50, 50), 2)
        
        if ui_state.state == STATE_CALIBRATING:
            # Title
            cv2.putText(canvas, "AUTO-ALIGNING ACTIVE", (panel_x + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)

            # Simple elegant instruction HUD
            cv2.putText(canvas, "1. Bring Rubik's Cube to center", (panel_x + 20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "2. Face any side to the camera", (panel_x + 20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "3. System will auto-lockon", (panel_x + 20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

            # Show Bounding Box size and Center coordinate status if localized
            if 'auto_success' in locals() and auto_success:
                cv2.putText(canvas, "STATUS: CUBE DETECTED", (panel_x + 20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Est. Distance: {tvec_auto[2][0]:.1f} mm", (panel_x + 20, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
            else:
                cv2.putText(canvas, "STATUS: SEARCHING...", (panel_x + 20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 128, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "Ensure cube is visible & near center", (panel_x + 20, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1, cv2.LINE_AA)

        elif ui_state.state == STATE_SCANNING:
            draw_cube_net(canvas, panel_x, scanned_faces, scanned_colors, active_face_name, tracker.sticker_colors)

        elif ui_state.state == STATE_TRACKING:
            draw_cube_net(canvas, panel_x, {f: True for f in ["F", "B", "R", "L", "U", "D"]}, cube_to_flat_state(virtual_cube), None, None)

        # --- Common Debug Feature Toggle Panel (always visible, Y=310~420) ---
        _dbg_y0 = 310
        cv2.line(canvas, (panel_x + 10, _dbg_y0 - 10), (panel_x + 370, _dbg_y0 - 10), (50, 50, 55), 1)
        cv2.putText(canvas, "DEBUG FEATURE OVERLAY", (panel_x + 20, _dbg_y0 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 150, 155), 1, cv2.LINE_AA)

        _cb_items = [
            ("show_lk",      "LK  (Green)",      (0, 200, 0),   panel_x + 20,  _dbg_y0 + 30, panel_x + 175, _dbg_y0 + 55),
            ("show_anchors", "Anchor (Cyan)",     (200, 180, 0), panel_x + 200, _dbg_y0 + 30, panel_x + 370, _dbg_y0 + 55),
            ("show_outliers","Outlier (Red)",     (0, 0, 200),   panel_x + 20,  _dbg_y0 + 68, panel_x + 175, _dbg_y0 + 93),
            ("show_labels",  "Labels (Text)",     (180, 180, 180),panel_x + 200, _dbg_y0 + 68, panel_x + 370, _dbg_y0 + 93),
        ]
        for attr, label_txt, label_col, bx1, by1, bx2, by2 in _cb_items:
            is_on = getattr(ui_state, attr)
            box_color = (55, 55, 58) if not is_on else (20, 20, 22)
            border_color = label_col if is_on else (80, 80, 85)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color, -1)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), border_color, 1, cv2.LINE_AA)
            # Checkbox square (10x10)
            cx_cb, cy_cb = bx1 + 9, (by1 + by2) // 2
            cv2.rectangle(canvas, (cx_cb - 5, cy_cb - 5), (cx_cb + 5, cy_cb + 5), border_color, 1, cv2.LINE_AA)
            if is_on:
                cv2.line(canvas, (cx_cb - 4, cy_cb), (cx_cb - 1, cy_cb + 3), label_col, 2, cv2.LINE_AA)
                cv2.line(canvas, (cx_cb - 1, cy_cb + 3), (cx_cb + 4, cy_cb - 3), label_col, 2, cv2.LINE_AA)
            txt_col = label_col if is_on else (100, 100, 105)
            cv2.putText(canvas, label_txt, (cx_cb + 10, cy_cb + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, txt_col, 1, cv2.LINE_AA)

        cv2.line(canvas, (panel_x + 10, _dbg_y0 + 105), (panel_x + 370, _dbg_y0 + 105), (50, 50, 55), 1)

        # --- Shortcut hints (common bottom section) ---
        if ui_state.state == STATE_CALIBRATING:
            # Help HUD keys description
            cv2.putText(canvas, "SHORTCUTS:", (panel_x + 20, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[SPACE] Reset Tracking   [ESC] Exit", (panel_x + 20, 670), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)

        elif ui_state.state == STATE_SCANNING:
            cv2.putText(canvas, "SHORTCUTS:", (panel_x + 20, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[ENTER] Scan Face  [SPACE] Back to Calib", (panel_x + 20, 670), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[ESC] Exit", (panel_x + 20, 695), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)

        elif ui_state.state == STATE_TRACKING:
            cv2.putText(canvas, "SHORTCUTS:", (panel_x + 20, 645), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[U/D/R/L/F/B] Manual Move  [SPACE] Reset", (panel_x + 20, 670), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(canvas, "[ESC] Exit", (panel_x + 20, 695), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)


        cv2.imshow("Rigid 3D Cube Tracker", canvas)
        
        raw_key = cv2.waitKeyEx(1)
        key = raw_key & 0xFF
        
        if key == 27:  # ESC to Quit
            break
        elif key == 32:  # SPACE to Reset state
            print("[INFO] Resetting tracker to auto-alignment guide.")
            ui_state.state = STATE_CALIBRATING
                
        elif key in [13, 10]:  # ENTER to Scan Face
            if ui_state.state == STATE_SCANNING and tracker.rvec is not None and tracker.tvec is not None:
                # 1. Find all visible faces based on look vector
                visible_faces = []
                R_cl, _ = cv2.Rodrigues(tracker.rvec)
                t_flat = tracker.tvec.flatten()
                look_vector = t_flat / np.linalg.norm(t_flat)
                
                face_normals = {
                    "F": np.array([0, 0, 1], dtype=np.float32),
                    "B": np.array([0, 0, -1], dtype=np.float32),
                    "R": np.array([1, 0, 0], dtype=np.float32),
                    "L": np.array([-1, 0, 0], dtype=np.float32),
                    "U": np.array([0, 1, 0], dtype=np.float32),
                    "D": np.array([0, -1, 0], dtype=np.float32)
                }
                
                for f_name, normal in face_normals.items():
                    n_c = R_cl.dot(normal)
                    if np.dot(n_c, look_vector) < 0.15: # facing camera
                        visible_faces.append(f_name)
                
                face_indices = {"F": 0, "B": 1, "R": 2, "L": 3, "U": 4, "D": 5}
                scanned_any = False
                
                # 2. Selectively scan only faces without 'Unknown' stickers
                for f_name in visible_faces:
                    face_idx = face_indices[f_name]
                    start = face_idx * 9
                    active_colors = tracker.sticker_colors[start:start+9]
                    
                    if "Unknown" in active_colors:
                        print(f"[INFO] Skipping face {f_name} scan: contains 'Unknown' stickers.")
                        continue
                        
                    scanned_colors[start:start+9] = active_colors
                    scanned_faces[f_name] = True
                    print(f"[SUCCESS] Face {f_name} scanned and locked: {active_colors}")
                    scanned_any = True
                    
                if not scanned_any:
                    print("[WARNING] No faces were scanned. Ensure visible faces are not obscured and have no 'Unknown' stickers.")
                else:
                    if all(scanned_faces.values()):
                        print("[SUCCESS] All 6 faces scanned! Reconstructing virtual cube state S_0...")
                        try:
                            virtual_cube = build_pc_cube(scanned_colors)
                            ui_state.state = STATE_TRACKING
                            print("[SUCCESS] Virtual cube S_0 successfully initialized. Starting transition-based reverse tracking!")
                        except Exception as e:
                            print(f"[ERROR] Failed to construct valid Cube from scanned colors: {e}. Resetting scanned faces.")
                            scanned_faces = {f: False for f in ["F", "B", "R", "L", "U", "D"]}
                            
        # Keyboard manual moves in tracking state
        elif ui_state.state == STATE_TRACKING:
            if key == ord('u'): virtual_cube.perform_step("U")
            elif key == ord('U'): virtual_cube.perform_step("U'")
            elif key == ord('d'): virtual_cube.perform_step("D")
            elif key == ord('D'): virtual_cube.perform_step("D'")
            elif key == ord('r'): virtual_cube.perform_step("R")
            elif key == ord('R'): virtual_cube.perform_step("R'")
            elif key == ord('l'): virtual_cube.perform_step("L")
            elif key == ord('L'): virtual_cube.perform_step("L'")
            elif key == ord('f'): virtual_cube.perform_step("F")
            elif key == ord('F'): virtual_cube.perform_step("F'")
            elif key == ord('b'): virtual_cube.perform_step("B")
            elif key == ord('B'): virtual_cube.perform_step("B'")
            
        pass

    cap.release()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
