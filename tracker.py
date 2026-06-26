import cv2
import numpy as np
import itertools
from cube_masker import CubeMasker

class CubeTracker:
    def __init__(self, cube_size_mm=56.0):
        self.cube_size = cube_size_mm
        self.half_size = cube_size_mm / 2.0
        s = self.half_size
        
        # 1. Define 8 corners of the cube for rendering the guide wireframe
        self.vertices_3d = np.array([
            [-s, -s, -s], # 0
            [ s, -s, -s], # 1
            [ s,  s, -s], # 2
            [-s,  s, -s], # 3
            [-s, -s,  s], # 4
            [ s, -s,  s], # 5
            [ s,  s,  s], # 6
            [-s,  s,  s]  # 7
        ], dtype=np.float32)
        
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0), # Bottom face
            (4, 5), (5, 6), (6, 7), (7, 4), # Top face
            (0, 4), (1, 5), (2, 6), (3, 7)  # Vertical edges
        ]
        
        # 2. Define 24 internal grid lines
        c1 = -s / 3.0
        c2 = s / 3.0
        self.grid_lines_3d = []
        for z_val in [s, -s]:
            self.grid_lines_3d.append((np.array([c1, -s, z_val], dtype=np.float32), np.array([c1, s, z_val], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([c2, -s, z_val], dtype=np.float32), np.array([c2, s, z_val], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([-s, c1, z_val], dtype=np.float32), np.array([s, c1, z_val], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([-s, c2, z_val], dtype=np.float32), np.array([s, c2, z_val], dtype=np.float32)))
        for x_val in [s, -s]:
            self.grid_lines_3d.append((np.array([x_val, c1, -s], dtype=np.float32), np.array([x_val, c1, s], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([x_val, c2, -s], dtype=np.float32), np.array([x_val, c2, s], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([x_val, -s, c1], dtype=np.float32), np.array([x_val, s, c1], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([x_val, -s, c2], dtype=np.float32), np.array([x_val, s, c2], dtype=np.float32)))
        for y_val in [s, -s]:
            self.grid_lines_3d.append((np.array([c1, y_val, -s], dtype=np.float32), np.array([c1, y_val, s], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([c2, y_val, -s], dtype=np.float32), np.array([c2, y_val, s], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([-s, y_val, c1], dtype=np.float32), np.array([s, y_val, c1], dtype=np.float32)))
            self.grid_lines_3d.append((np.array([-s, y_val, c2], dtype=np.float32), np.array([s, y_val, c2], dtype=np.float32)))
            
        self.grid_pts_3d = np.array([pt for line in self.grid_lines_3d for pt in line], dtype=np.float32)
        
        # 3. Define 54 stickers
        h_stk = 7.75  # sticker half size (sticker is 15.5mm wide)
        cell_coords = [-18.667, 0.0, 18.667]
        
        face_defs = [
            # Front (+Z), index 0
            {"normal": np.array([0, 0, 1], dtype=np.float32), "u_axis": 0, "u_sign": 1.0, "v_axis": 1, "v_sign": -1.0, "const_axis": 2, "const_sign": 1.0},
            # Back (-Z), index 1
            {"normal": np.array([0, 0, -1], dtype=np.float32), "u_axis": 0, "u_sign": -1.0, "v_axis": 1, "v_sign": -1.0, "const_axis": 2, "const_sign": -1.0},
            # Right (+X), index 2
            {"normal": np.array([1, 0, 0], dtype=np.float32), "u_axis": 2, "u_sign": -1.0, "v_axis": 1, "v_sign": -1.0, "const_axis": 0, "const_sign": 1.0},
            # Left (-X), index 3
            {"normal": np.array([-1, 0, 0], dtype=np.float32), "u_axis": 2, "u_sign": 1.0, "v_axis": 1, "v_sign": -1.0, "const_axis": 0, "const_sign": -1.0},
            # Up (+Y), index 4
            {"normal": np.array([0, 1, 0], dtype=np.float32), "u_axis": 0, "u_sign": 1.0, "v_axis": 2, "v_sign": 1.0, "const_axis": 1, "const_sign": 1.0},
            # Down (-Y), index 5
            {"normal": np.array([0, -1, 0], dtype=np.float32), "u_axis": 0, "u_sign": 1.0, "v_axis": 2, "v_sign": -1.0, "const_axis": 1, "const_sign": -1.0},
        ]
        
        self.stickers_3d = []
        for face_idx, fdef in enumerate(face_defs):
            for r in range(3):
                for c in range(3):
                    u = cell_coords[c]
                    v = cell_coords[r]
                    
                    center = np.zeros(3, dtype=np.float32)
                    center[fdef["const_axis"]] = fdef["const_sign"] * s
                    center[fdef["u_axis"]] = fdef["u_sign"] * u
                    center[fdef["v_axis"]] = fdef["v_sign"] * v
                    
                    corners2d = [
                        (u - h_stk, v - h_stk),
                        (u + h_stk, v - h_stk),
                        (u + h_stk, v + h_stk),
                        (u - h_stk, v + h_stk)
                    ]
                    corners3d = []
                    for uc, vc in corners2d:
                        pt3d = np.zeros(3, dtype=np.float32)
                        pt3d[fdef["const_axis"]] = fdef["const_sign"] * s
                        pt3d[fdef["u_axis"]] = fdef["u_sign"] * uc
                        pt3d[fdef["v_axis"]] = fdef["v_sign"] * vc
                        corners3d.append(pt3d)
                        
                    self.stickers_3d.append({
                        "face_idx": face_idx,
                        "row": r,
                        "col": c,
                        "center": center,
                        "corners": np.array(corners3d, dtype=np.float32),
                        "normal": fdef["normal"]
                    })
                    
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvec = None
        self.tvec = None
        
        # Mapped sticker colors (54 elements)
        self.sticker_colors = ["Unknown"] * 54
        self.active_pts_3d = np.zeros((0, 3), dtype=np.float32)
        self.active_pts_2d = np.zeros((0, 2), dtype=np.float32)
        self.current_frame_vision = ["Unknown"] * 54

        # Debug point classification (for real-time overlay rendering)
        # Each entry: {"type": "LK"|"Anchor"|"Outlier", "pt2d": (x,y), "label": "V0"|"F"|"U"...}
        self.debug_pts = []

        # Optical flow tracking state
        self.prev_gray = None       # Grayscale of last tracked frame
        self.lk_pts_2d = None       # N×1×2 float32 – current tracked 2D corners
        self.lk_pts_3d = None       # N×3 float32 – corresponding 3D corners

        # Periodic re-seeding counter
        self.frame_count = 0
        self.reseed_interval = 40   # Re-seed every 40 frames (~2.5 sec at 15fps)

    def get_pt_info(self, pt3d):
        """
        Given a 3D point (in cube local coordinates), returns a short label string:
        - 'V0'..'V7' if close to a cube vertex (within 15mm)
        - 'F','B','R','L','U','D' if close to a sticker corner (face index 0..5)
        - '?' otherwise
        """
        tol = 15.0  # mm tolerance
        pt3d = np.array(pt3d, dtype=np.float32)

        # Check cube vertices first
        for vi, vert in enumerate(self.vertices_3d):
            if np.linalg.norm(pt3d - vert) < tol:
                return f"V{vi}"

        # Check sticker corners
        face_names = ["F", "B", "R", "L", "U", "D"]
        best_dist = tol
        best_label = "?"
        for stk in self.stickers_3d:
            for corner in stk["corners"]:
                d = np.linalg.norm(pt3d - corner)
                if d < best_dist:
                    best_dist = d
                    best_label = face_names[stk["face_idx"]]

        return best_label

    def intersect_ray_with_cube(self, ray_origin, ray_direction):
        """
        Intersects a 3D ray (origin + lambda * direction) with the 3D cube faces.
        Returns the local 3D coordinate of the closest intersection point, or None.
        """
        s = self.half_size
        epsilon = 1e-5
        
        best_lambda = float('inf')
        best_pt_3d = None
        
        # 6 faces of the cube
        faces = [
            (0, s), (0, -s),
            (1, s), (1, -s),
            (2, s), (2, -s)
        ]
        
        for axis, val in faces:
            d_val = ray_direction[axis]
            if abs(d_val) < 1e-7:
                continue
            
            lam = (val - ray_origin[axis]) / d_val
            if lam <= epsilon:
                continue
            
            pt = ray_origin + lam * ray_direction
            
            in_bounds = True
            for other_axis in range(3):
                if other_axis == axis:
                    continue
                if not (-s - 1.0 <= pt[other_axis] <= s + 1.0):  # 1.0mm tolerance
                    in_bounds = False
                    break
            
            if in_bounds and lam < best_lambda:
                best_lambda = lam
                best_pt_3d = pt
                
        return best_pt_3d

    def get_ray_in_local(self, u, v, rvec, tvec):
        """
        Computes the ray origin and normalized direction in the cube's local coordinate system.
        """
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        
        d_c = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float32)
        d_c /= np.linalg.norm(d_c)
        
        R, _ = cv2.Rodrigues(rvec)
        R_T = R.T
        ray_origin_local = -R_T.dot(tvec.flatten())
        ray_direction_local = R_T.dot(d_c)
        
        return ray_origin_local, ray_direction_local

    def detect_stickers(self, frame, roi_mask=None):
        """
        Detects potential sticker quadrilaterals in the frame and classifies their color in HSV space.
        If roi_mask is provided, only detects stickers inside the mask region.
        Returns a list of dicts with shape properties and color.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Preprocessing: Blur + Adaptive Thresholding
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 45, 2
        )
        
        # Apply ROI mask to eliminate background false positives
        if roi_mask is not None:
            thresh = cv2.bitwise_and(thresh, roi_mask)
        
        # Find contours using RETR_LIST to catch interior boundaries (holes)
        contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        hsv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        
        detected = []
        for c in contours:
            area = cv2.contourArea(c)
            # Filter by area (between 100 and 40000 pixels)
            if not (100 < area < 40000):
                continue
                
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.05 * peri, True)
            
            # We want convex quadrilaterals
            if len(approx) == 4 and cv2.isContourConvex(approx):
                corners = approx.reshape(4, 2).astype(np.float32)
                
                # Check aspect ratio
                rect = cv2.minAreaRect(c)
                (rx, ry), (rw, rh), angle = rect
                if rw == 0 or rh == 0:
                    continue
                aspect = float(rw) / rh if rw > rh else float(rh) / rw
                if aspect > 2.0:
                    continue
                    
                # Compute center
                cx = int(np.mean(corners[:, 0]))
                cy = int(np.mean(corners[:, 1]))
                
                if not (0 <= cx < w and 0 <= cy < h):
                    continue
                
                # --- 5-Point Sampling (Center + 4 diagonals) ---
                # Sample locations at 35% distance from the center to each of the 4 corners
                sample_pts = [(cx, cy)] # Point 0: Center
                for pt in corners:
                    sx = int(cx + 0.35 * (pt[0] - cx))
                    sy = int(cy + 0.35 * (pt[1] - cy))
                    sample_pts.append((np.clip(sx, 0, w - 1), np.clip(sy, 0, h - 1)))
                
                # Collect HSV measurements for all 5 points
                hsv_samples = []
                color_samples = []
                for sx, sy in sample_pts:
                    y1, y2 = max(0, sy-2), min(h, sy+3)
                    x1, x2 = max(0, sx-2), min(w, sx+3)
                    patch = hsv_img[y1:y2, x1:x2]
                    if patch.size > 0:
                        mean_hsv = np.median(patch.reshape(-1, 3), axis=0)
                        ch, cs, cv = mean_hsv[0], mean_hsv[1], mean_hsv[2]
                        hsv_samples.append((ch, cs, cv))
                        color_samples.append(self.classify_hsv_color(ch, cs, cv))
                    else:
                        hsv_samples.append((0, 0, 0))
                        color_samples.append("Unknown")
                
                # Intelligent classification with White-Logo protection:
                # If 3 or more of the 4 corner samples are classified as "White",
                # and the center is classified as "Blue" (or others), we override and class as "White".
                center_color = color_samples[0]
                edge_colors = color_samples[1:]
                white_edge_count = edge_colors.count("White")
                
                if white_edge_count >= 3:
                    color_name = "White"
                else:
                    # Otherwise, yield to majority vote or center color
                    # If center is not Unknown, trust center, else use majority of edges
                    if center_color != "Unknown":
                        color_name = center_color
                    else:
                        # Simple majority vote among valid colors
                        valid_edges = [col for col in edge_colors if col != "Unknown"]
                        if valid_edges:
                            color_name = max(set(valid_edges), key=valid_edges.count)
                        else:
                            color_name = "Unknown"
                
                detected.append({
                    "contour": approx,
                    "center": (cx, cy),
                    "corners": corners,
                    "sample_pts": sample_pts,      # for visual debug display
                    "hsv_samples": hsv_samples,    # for visual debug display
                    "color_samples": color_samples,# for visual debug display
                    "color": color_name,
                    "hsv": hsv_samples[0]          # primary center HSV fallback
                })
                
        return detected

    def _build_roi_mask(self, frame, rvec, tvec, margin=40):
        """
        Builds a binary mask covering only the projected cube bounding box + margin.
        This eliminates background false positives (mouse pad edges, table corners, etc.).
        """
        h, w = frame.shape[:2]
        proj_pts, _ = cv2.projectPoints(self.vertices_3d, rvec, tvec, self.camera_matrix, self.dist_coeffs)
        proj_pts = proj_pts.reshape(-1, 2)
        
        x_min = max(0, int(np.min(proj_pts[:, 0])) - margin)
        x_max = min(w, int(np.max(proj_pts[:, 0])) + margin)
        y_min = max(0, int(np.min(proj_pts[:, 1])) - margin)
        y_max = min(h, int(np.max(proj_pts[:, 1])) + margin)
        
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y_min:y_max, x_min:x_max] = 255
        return mask

    def classify_hsv_color(self, h, s, v, sticker_idx=None):
        # 살색(피부색) 오검출 차단 필터:
        # Red/Orange 스티커는 채도가 매우 높은 반면(S > 100), 피부색은 채도가 상대적으로 낮음(S < 95)
        # 스티커 위에 손가락이 덮일 때 H=164, S=17, V=185 부근의 살색이 White 등으로 오감지되는 현상을 차단합니다.
        is_skin_suspect = ((h < 20 or h > 160) and 12 < s < 95 and v > 40)
        if is_skin_suspect:
            return "Unknown"

        # White has low saturation, reasonable brightness (loosened to s<65, v>90 to handle shadows)
        # White-balance distortion compensation: 
        # Under bluish camera white balance, white stickers can measure high saturation (s < 125) and high brightness (v > 180) around blue/cyan hue (85 <= h <= 125).
        # We classify this as White, while actual Blue stickers typically have lower brightness (v <= 180) or higher saturation (s >= 125).
        # Also, if we know this is a sticker belonging to the U-face (indices 36-44), we loosen white thresholds even further.
        is_bluish_white = (85 <= h <= 125 and s < 125 and v > 180)
        is_u_face_suspect = (sticker_idx is not None and 36 <= sticker_idx <= 44 and s < 135 and v > 150)
        
        if (s < 65 and v > 90) or is_bluish_white or is_u_face_suspect:
            return "White"
        
        # Color classification based on Hue
        if h < 8 or h > 165:
            return "Red"
        elif h < 22:
            return "Orange"
        elif h < 38:
            return "Yellow"
        elif h < 80:
            return "Green"
        elif h < 135:
            return "Blue"
        else:
            return "Unknown"

    def autofit_pose(self, hsv, gray, hand_landmarks_2d=None):
        """
        Attempts to automatically fit the 3D cube model to the center of the image
        based on the detected cube mask's centroid and size (area).
        Returns success (bool), rvec (3x1), tvec (3x1).
        """
        cube_mask = CubeMasker.get_cube_mask(hsv, gray)
        self.cube_mask = cube_mask
        
        # Build exclusion mask if hand is present
        h, w = gray.shape[:2]
        exclusion_mask = np.zeros((h, w), dtype=np.uint8)
        if hand_landmarks_2d is not None and len(hand_landmarks_2d) > 0:
            hand_pts = np.array(hand_landmarks_2d, dtype=np.int32)
            hull = cv2.convexHull(hand_pts)
            cv2.drawContours(exclusion_mask, [hull], -1, 255, -1)
            for pt in hand_pts:
                cv2.circle(exclusion_mask, tuple(pt), 35, 255, -1)
        
        # Find contours of the cube mask
        contours, _ = cv2.findContours(cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, None, None
            
        # Get the largest contour near center
        best_c = None
        max_area = 0
        cx_target, cy_target = w // 2, h // 2
        for c in contours:
            area = cv2.contourArea(c)
            if area < 3000: # Needs to be reasonably large (3000+ pixels)
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            if np.hypot(cx - cx_target, cy - cy_target) < 220:
                if area > max_area:
                    max_area = area
                    best_c = c
                    
        if best_c is None:
            return False, None, None
            
        # We have a candidate contour. Calculate bounding rect
        x_b, y_b, w_b, h_b = cv2.boundingRect(best_c)
        cx = x_b + w_b / 2.0
        cy = y_b + h_b / 2.0
        
        # Estimate depth Z based on bounding box width/height average
        f_est = 597.0 # Default focal length in sliders
        if self.camera_matrix is not None:
            f_est = self.camera_matrix[0, 0]
            
        size_px = (w_b + h_b) / 2.0
        if size_px == 0:
            return False, None, None
            
        # Z = (f * W_cube_projected) / size_px
        # W_cube_projected is approx 1.35x real size due to Yaw=-45/Pitch=25 degrees width projection
        z_est = (f_est * self.cube_size * 1.35) / size_px
        
        # Ensure z_est is physically plausible (e.g. 150mm to 600mm)
        if not (150.0 <= z_est <= 600.0):
            return False, None, None
            
        # Project X, Y back to 3D space
        cx_cam = w / 2.0
        cy_cam = h / 2.0
        if self.camera_matrix is not None:
            cx_cam = self.camera_matrix[0, 2]
            cy_cam = self.camera_matrix[1, 2]
            
        x_est = (cx - cx_cam) * z_est / f_est
        y_est = (cy - cy_cam) * z_est / f_est
        
        tvec = np.array([x_est, y_est, z_est], dtype=np.float32).reshape(3, 1)
        
        # Setup initial rotation matching default camera view (e.g. Pitch = 25 deg, Yaw = -45 deg)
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
        R_init = R_pitch @ R_yaw
        rvec, _ = cv2.Rodrigues(R_init)
        
        return True, rvec, tvec

    def sample_sticker_color(self, hsv_img, proj_center, proj_corners, cube_mask, exclusion_mask, sticker_idx=None):
        cx, cy = int(round(proj_center[0])), int(round(proj_center[1]))
        h, w = hsv_img.shape[:2]
        
        if not (0 <= cx < w and 0 <= cy < h):
            return "Unknown"
            
        # Check if the center lies outside the hand exclusion mask (cube_mask check removed to handle shadows)
        if exclusion_mask[cy, cx] > 0:
            return "Unknown"
            
        # 5-Point Sampling
        sample_pts = [(cx, cy)]
        for pt in proj_corners:
            sx = int(round(cx + 0.35 * (pt[0] - cx)))
            sy = int(round(cy + 0.35 * (pt[1] - cy)))
            sample_pts.append((np.clip(sx, 0, w - 1), np.clip(sy, 0, h - 1)))
            
        hsv_samples = []
        color_samples = []
        obscured_count = 0
        for sx, sy in sample_pts:
            # Check if any sample point is on the hand (cube_mask check removed to handle shadows)
            if exclusion_mask[sy, sx] > 0:
                hsv_samples.append((0, 0, 0))
                color_samples.append("Unknown")
                obscured_count += 1
                continue
                
            y1, y2 = max(0, sy-2), min(h, sy+3)
            x1, x2 = max(0, sx-2), min(w, sx+3)
            patch = hsv_img[y1:y2, x1:x2]
            if patch.size > 0:
                mean_hsv = np.median(patch.reshape(-1, 3), axis=0)
                ch, cs, cv = mean_hsv[0], mean_hsv[1], mean_hsv[2]
                hsv_samples.append((ch, cs, cv))
                color_samples.append(self.classify_hsv_color(ch, cs, cv, sticker_idx))
            else:
                hsv_samples.append((0, 0, 0))
                color_samples.append("Unknown")
                obscured_count += 1

        # If 3 or more points are obscured/Unknown, or center is Unknown, classify as Unknown
        if obscured_count >= 3 or color_samples[0] == "Unknown":
            return "Unknown"
                
        # White logo protection: if at least 2 edges are White, force to White.
        # For U-face Center (40), even 1 white edge is enough to classify as White (highly logo-protected)
        center_color = color_samples[0]
        edge_colors = color_samples[1:]
        white_edge_count = edge_colors.count("White")
        
        is_u_center_logo = (sticker_idx == 40 and (white_edge_count >= 1 or "White" in edge_colors))
        if white_edge_count >= 2 or is_u_center_logo:
            return "White"
        else:
            if center_color != "Unknown":
                return center_color
            else:
                valid_edges = [col for col in edge_colors if col != "Unknown"]
                if valid_edges:
                    return max(set(valid_edges), key=valid_edges.count)
                else:
                    return "Unknown"



    def _seed_corners_from_image(self, gray, cube_mask, exclusion_mask, proj_2d_arr, pts3d_arr, match_thresh=22.0, max_corners=150):
        """
        Shi-Tomasi corner detection within the cube mask, matched to projected 3D corners.
        Returns (matched_2d, matched_3d) arrays, or (None, None) if insufficient matches.
        """
        search_mask = cv2.bitwise_and(cube_mask, cv2.bitwise_not(exclusion_mask))
        if np.sum(search_mask > 0) < 200:
            return None, None

        detected = cv2.goodFeaturesToTrack(
            gray, maxCorners=max_corners, qualityLevel=0.008,
            minDistance=7, mask=search_mask
        )
        if detected is None or len(detected) < 8:
            return None, None

        detected = detected.reshape(-1, 2)
        matched_2d, matched_3d = [], []
        used_proj = set()

        for det_pt in detected:
            dists = np.linalg.norm(proj_2d_arr - det_pt, axis=1)
            min_idx = int(np.argmin(dists))
            if dists[min_idx] < match_thresh and min_idx not in used_proj:
                used_proj.add(min_idx)
                matched_2d.append(det_pt)
                matched_3d.append(pts3d_arr[min_idx])

        if len(matched_2d) < 12:
            return None, None

        return np.array(matched_2d, dtype=np.float32), np.array(matched_3d, dtype=np.float32)

    def init_tracking(self, frame, rvec, tvec, camera_matrix, dist_coeffs, hand_landmarks_2d=None):
        """
        Initializes tracking using Shi-Tomasi corner detection within the cube mask,
        matched to projected 3D sticker corners for accurate LK seeding.
        Falls back to pure projected corners if image matching yields insufficient points.
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.rvec = rvec.copy()
        self.tvec = tvec.copy()
        self.current_frame_vision = ["Unknown"] * 54
        self.frame_count = 0

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cube_mask = CubeMasker.get_cube_mask(hsv, gray, rvec, tvec, camera_matrix, dist_coeffs, self.vertices_3d)
        self.cube_mask = cube_mask

        h, w = frame.shape[:2]

        exclusion_mask = np.zeros((h, w), dtype=np.uint8)
        if hand_landmarks_2d is not None and len(hand_landmarks_2d) > 0:
            hand_pts = np.array(hand_landmarks_2d, dtype=np.int32)
            hull = cv2.convexHull(hand_pts)
            cv2.drawContours(exclusion_mask, [hull], -1, 255, -1)
            for pt in hand_pts:
                cv2.circle(exclusion_mask, tuple(pt), 35, 255, -1)

        R, _ = cv2.Rodrigues(self.rvec)
        t_flat = self.tvec.flatten()
        look_vector = t_flat / np.linalg.norm(t_flat)

        # --- Collect all visible sticker projected corners ---
        proj_corners_all_2d = []
        corners_all_3d = []

        centers_3d = np.array([stk["center"] for stk in self.stickers_3d], dtype=np.float32)
        proj_centers, _ = cv2.projectPoints(centers_3d, self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
        proj_centers = proj_centers.reshape(-1, 2)

        for i, stk in enumerate(self.stickers_3d):
            n_c = R.dot(stk["normal"])
            if np.dot(n_c, look_vector) < 0.15:
                pu, pv = proj_centers[i]
                cx, cy = int(round(pu)), int(round(pv))
                if 10 <= cx < w - 10 and 10 <= cy < h - 10:
                    if cube_mask[cy, cx] > 0 and exclusion_mask[cy, cx] == 0:
                        proj_c, _ = cv2.projectPoints(stk["corners"], self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
                        proj_c = proj_c.reshape(4, 2)

                        sampled_color = self.sample_sticker_color(hsv, proj_centers[i], proj_c, cube_mask, exclusion_mask, sticker_idx=i)
                        self.sticker_colors[i] = sampled_color
                        self.current_frame_vision[i] = sampled_color

                        for j in range(4):
                            proj_corners_all_2d.append(proj_c[j])
                            corners_all_3d.append(stk["corners"][j])

        if len(corners_all_3d) < 12:
            return False

        pts3d_proj = np.array(corners_all_3d, dtype=np.float32)
        pts2d_proj = np.array(proj_corners_all_2d, dtype=np.float32)

        # --- Shi-Tomasi seeding: match real image corners to projected 3D corners ---
        pts2d_final, pts3d_final = self._seed_corners_from_image(
            gray, cube_mask, exclusion_mask, pts2d_proj, pts3d_proj, match_thresh=22.0
        )
        if pts2d_final is None:
            # Fallback: use projected positions
            pts2d_final = pts2d_proj
            pts3d_final = pts3d_proj
        else:
            print(f"[Tracker] Shi-Tomasi seeding: {len(pts2d_final)} corners matched")

        # --- solvePnP with best available points ---
        success, rvec_opt, tvec_opt = cv2.solvePnP(
            pts3d_final, pts2d_final,
            self.camera_matrix, self.dist_coeffs,
            rvec=self.rvec.copy(), tvec=self.tvec.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return False

        if np.linalg.norm(tvec_opt.flatten() - self.tvec.flatten()) > 100.0:
            return False

        self.rvec = rvec_opt
        self.tvec = tvec_opt
        self.active_pts_3d = pts3d_final
        self.active_pts_2d = pts2d_final
        self.lk_pts_2d = pts2d_final.reshape(-1, 1, 2).astype(np.float32)
        self.lk_pts_3d = pts3d_final
        self.prev_gray = gray
        return True


    def track(self, frame, ransac_error=6.0, hand_landmarks_2d=None):
        """
        Tracks cube pose using Lucas-Kanade optical flow + 2-stage solvePnP Refinement.
        Sequence Fix: 1st stage PnP estimates current rough pose, updates masking, 
        and 2nd stage PnP refines final tracking feature matrices.
        """
        if self.prev_gray is None or self.lk_pts_2d is None or len(self.lk_pts_2d) < 4: # Reduced minimum features to 4 to prevent easy drops
            return False, None, None, None

        self.debug_pts = []  # Reset debug points each frame
        self.current_frame_vision = ["Unknown"] * 54

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # --- Step 1: Build hand landmarks exclusion mask ---
        exclusion_mask = np.zeros((h, w), dtype=np.uint8)
        if hand_landmarks_2d is not None and len(hand_landmarks_2d) > 0:
            hand_pts = np.array(hand_landmarks_2d, dtype=np.int32)
            hull = cv2.convexHull(hand_pts)
            cv2.drawContours(exclusion_mask, [hull], -1, 255, -1)
            for pt in hand_pts:
                cv2.circle(exclusion_mask, tuple(pt), 35, 255, -1)

        # --- Step 2: Lucas-Kanade optical flow ---
        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        )
        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.lk_pts_2d, None, **lk_params
        )

        good = (status.flatten() == 1)

        # Track which original indices became outliers (for debug)
        all_pts2d_flat = new_pts.reshape(-1, 2)
        all_pts3d_flat = self.lk_pts_3d

        # Filter out features inside the hand exclusion mask for the 1st-stage PnP
        if np.sum(good) > 0:
            pts2d_flat = new_pts.reshape(-1, 2)
            for idx in range(len(pts2d_flat)):
                if good[idx]:
                    gx, gy = int(round(pts2d_flat[idx][0])), int(round(pts2d_flat[idx][1]))
                    if 0 <= gx < w and 0 <= gy < h:
                        if exclusion_mask[gy, gx] > 0:
                            good[idx] = False
                            # Mark as hand-occluded outlier
                            label = self.get_pt_info(all_pts3d_flat[idx])
                            self.debug_pts.append({"type": "Outlier", "pt2d": (int(pts2d_flat[idx][0]), int(pts2d_flat[idx][1])), "label": label})

        n_good = int(np.sum(good))
        if n_good < 4:
            return False, None, None, None

        good_pts2d = new_pts.reshape(-1, 2)[good]
        good_pts3d = self.lk_pts_3d[good]

        # --- Step 2.1: 1st-stage solvePnP (Rough CURRENT Pose Estimation) ---
        ok_temp, rv_temp, tv_temp = cv2.solvePnP(
            good_pts3d, good_pts2d,
            self.camera_matrix, self.dist_coeffs,
            rvec=self.rvec.copy(), tvec=self.tvec.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok_temp:
            # Fallback to previous pose to prevent total lock failure
            rv_temp, tv_temp = self.rvec.copy(), self.tvec.copy()

        # --- Step 2.2: Generate Mask based on the estimated CURRENT Pose (Sequence Fix!) ---
        cube_mask = CubeMasker.get_cube_mask(hsv, gray, rv_temp, tv_temp, self.camera_matrix, self.dist_coeffs, self.vertices_3d)
        self.cube_mask = cube_mask

        # --- Step 2.3: Refined filter using the exact current frame mask ---
        if np.sum(good) > 0:
            pts2d_flat = new_pts.reshape(-1, 2)
            for idx in range(len(pts2d_flat)):
                if good[idx]:
                    gx, gy = int(round(pts2d_flat[idx][0])), int(round(pts2d_flat[idx][1]))
                    if 0 <= gx < w and 0 <= gy < h:
                        if cube_mask[gy, gx] == 0:
                            good[idx] = False
                            # Mark as cube-mask outlier
                            label = self.get_pt_info(all_pts3d_flat[idx])
                            self.debug_pts.append({"type": "Outlier", "pt2d": (int(pts2d_flat[idx][0]), int(pts2d_flat[idx][1])), "label": label})

        n_good = int(np.sum(good))
        if n_good < 4:
            return False, None, None, None

        good_pts2d = new_pts.reshape(-1, 2)[good]
        good_pts3d = self.lk_pts_3d[good]

        # --- Step 2.5: Motion Coherence Outlier Rejection ---
        if len(good_pts2d) >= 6:
            prev_good_pts2d = self.lk_pts_2d.reshape(-1, 2)[good]
            displacements = good_pts2d - prev_good_pts2d
            disp_lengths = np.linalg.norm(displacements, axis=1)
            median_disp = np.median(disp_lengths)
            coherent_mask = np.abs(disp_lengths - median_disp) < max(5.0, median_disp * 0.5)

            if np.sum(coherent_mask) >= 4:
                # Mark incoherent points as outliers before removing
                incoherent_pts2d = good_pts2d[~coherent_mask]
                incoherent_pts3d = good_pts3d[~coherent_mask]
                for ii in range(len(incoherent_pts2d)):
                    label = self.get_pt_info(incoherent_pts3d[ii])
                    self.debug_pts.append({"type": "Outlier", "pt2d": (int(incoherent_pts2d[ii][0]), int(incoherent_pts2d[ii][1])), "label": label})

                good_pts2d = good_pts2d[coherent_mask]
                good_pts3d = good_pts3d[coherent_mask]
                inliers_indices = np.where(good)[0]
                outliers_to_remove = inliers_indices[~coherent_mask]
                good[outliers_to_remove] = False

        # --- Step 2.6: Feature Clustering (Merge Close Features) ---
        if len(good_pts2d) >= 6:
            merged_2d = []
            merged_3d = []
            used = np.zeros(len(good_pts2d), dtype=bool)
            
            r_merge = 12.0
            contours_for_size, _ = cv2.findContours(cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours_for_size:
                best_c_size = max(contours_for_size, key=cv2.contourArea)
                _, _, w_b, h_b = cv2.boundingRect(best_c_size)
                r_merge = max(8.0, (w_b + h_b) * 0.025)
                
            for idx in range(len(good_pts2d)):
                if used[idx]:
                    continue
                dists = np.linalg.norm(good_pts2d - good_pts2d[idx], axis=1)
                neighbors = np.where((dists < r_merge) & (~used))[0]
                
                mean_2d = np.mean(good_pts2d[neighbors], axis=0)
                mean_3d = np.mean(good_pts3d[neighbors], axis=0)
                merged_2d.append(mean_2d)
                merged_3d.append(mean_3d)
                used[neighbors] = True
                
            good_pts2d = np.array(merged_2d, dtype=np.float32)
            good_pts3d = np.array(merged_3d, dtype=np.float32)

        # --- Step 2.7: Outer Convex Hull Corner Anchor Matching ---
        contours, _ = cv2.findContours(cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            best_c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(best_c) > 2000:
                peri = cv2.arcLength(best_c, True)
                approx = cv2.approxPolyDP(best_c, 0.025 * peri, True)
                approx_pts = approx.reshape(-1, 2).astype(np.float32)
                
                # Project vertices based on the rough CURRENT pose estimate
                proj_vertices, _ = cv2.projectPoints(self.vertices_3d, rv_temp, tv_temp, self.camera_matrix, self.dist_coeffs)
                proj_vertices = proj_vertices.reshape(8, 2)
                
                anchors_2d = []
                anchors_3d = []
                for idx, pv in enumerate(proj_vertices):
                    dists = np.linalg.norm(approx_pts - pv, axis=1)
                    if len(dists) > 0:
                        min_idx = np.argmin(dists)
                        if dists[min_idx] < 28.0: 
                            gx_a, gy_a = int(round(approx_pts[min_idx][0])), int(round(approx_pts[min_idx][1]))
                            if 0 <= gx_a < w and 0 <= gy_a < h:
                                if exclusion_mask[gy_a, gx_a] == 0:
                                    anchors_2d.append(approx_pts[min_idx])
                                    anchors_3d.append(self.vertices_3d[idx])
                
                if len(anchors_2d) > 0:
                    anchors_2d = np.array(anchors_2d, dtype=np.float32)
                    anchors_3d = np.array(anchors_3d, dtype=np.float32)

                    # Store anchor points for debug rendering (Cyan)
                    for ai in range(len(anchors_2d)):
                        label = self.get_pt_info(anchors_3d[ai])
                        self.debug_pts.append({"type": "Anchor", "pt2d": (int(anchors_2d[ai][0]), int(anchors_2d[ai][1])), "label": label})

                    good_pts2d = np.vstack([good_pts2d, anchors_2d])
                    good_pts3d = np.vstack([good_pts3d, anchors_3d])

        # --- Step 3: solvePnP with refined corners (2nd-stage Solve) ---
        if len(good_pts2d) < 4:
            return False, None, None, None

        ok, rv, tv = cv2.solvePnP(
            good_pts3d, good_pts2d,
            self.camera_matrix, self.dist_coeffs,
            rvec=rv_temp.copy(), tvec=tv_temp.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not ok:
            return False, None, None, None

        # --- Step 4: Reprojection-based outlier rejection ---
        proj_check, _ = cv2.projectPoints(good_pts3d, rv, tv, self.camera_matrix, self.dist_coeffs)
        proj_check = proj_check.reshape(-1, 2)
        reproj_err = np.linalg.norm(good_pts2d - proj_check, axis=1)
        inlier_thresh = max(ransac_error * 2.5, 15.0)
        inlier_mask = reproj_err < inlier_thresh
        n_inliers = int(np.sum(inlier_mask))

        if n_inliers < 4:
            return False, None, None, None

        # Mark reprojection outliers for debug
        for ii in range(len(good_pts2d)):
            label = self.get_pt_info(good_pts3d[ii])
            if inlier_mask[ii]:
                # Only store LK-type inliers here (Anchors already stored above)
                is_anchor = any(
                    abs(dp["pt2d"][0] - int(good_pts2d[ii][0])) < 3 and
                    abs(dp["pt2d"][1] - int(good_pts2d[ii][1])) < 3
                    for dp in self.debug_pts if dp["type"] == "Anchor"
                )
                if not is_anchor:
                    self.debug_pts.append({"type": "LK", "pt2d": (int(good_pts2d[ii][0]), int(good_pts2d[ii][1])), "label": label})
            else:
                # Reproj outlier – mark red
                self.debug_pts.append({"type": "Outlier", "pt2d": (int(good_pts2d[ii][0]), int(good_pts2d[ii][1])), "label": label})

        # If many outliers, refine pose using only inliers
        if n_inliers < n_good * 0.6:
            ok2, rv2, tv2 = cv2.solvePnP(
                good_pts3d[inlier_mask], good_pts2d[inlier_mask],
                self.camera_matrix, self.dist_coeffs,
                rvec=rv.copy(), tvec=tv.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok2:
                rv, tv = rv2, tv2

        # --- Step 5: Pose continuity check ---
        tvec_diff = np.linalg.norm(tv.flatten() - self.tvec.flatten())
        if tvec_diff > 200.0: # Loosened continuity check to allow faster hand movements
            return False, None, None, None

        # --- Step 6: Smooth pose update (EMA) ---
        alpha = 0.6
        self.rvec = alpha * rv + (1.0 - alpha) * self.rvec
        self.tvec = alpha * tv + (1.0 - alpha) * self.tvec

        # --- Step 6.5: IoU-based Drift Detection (Boundary Alignment Check) ---
        proj_vertices, _ = cv2.projectPoints(self.vertices_3d, self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
        proj_vertices = proj_vertices.reshape(-1, 2)
        hull = cv2.convexHull(proj_vertices.astype(np.int32))
        
        proj_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(proj_mask, [hull], -1, 255, -1)
        
        intersection = cv2.bitwise_and(proj_mask, cube_mask)
        union = cv2.bitwise_or(proj_mask, cube_mask)
        
        area_intersection = np.sum(intersection > 0)
        area_union = np.sum(union > 0)
        
        iou = area_intersection / area_union if area_union > 0 else 0.0
        
        # If IoU is below 45%, the wireframe has drifted away from the actual cube contour
        if iou < 0.45:
            # Clear tracking variables to force a hard reset to Auto-Calibration
            self.prev_gray = None
            self.lk_pts_2d = None
            self.lk_pts_3d = None
            return False, None, None, None

        # --- Step 7: Dynamic Color Update during Tracking ---
        hsv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        R_curr, _ = cv2.Rodrigues(self.rvec)
        t_flat = self.tvec.flatten()
        look_vector = t_flat / np.linalg.norm(t_flat)
        
        # Project centers and corners of all stickers
        centers_3d = np.array([stk["center"] for stk in self.stickers_3d], dtype=np.float32)
        proj_centers, _ = cv2.projectPoints(centers_3d, self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
        proj_centers = proj_centers.reshape(-1, 2)
        
        for i, stk in enumerate(self.stickers_3d):
            n_c = R_curr.dot(stk["normal"])
            if np.dot(n_c, look_vector) < 0.15: # facing camera
                proj_stk_pts, _ = cv2.projectPoints(stk["corners"], self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
                proj_stk_pts = proj_stk_pts.reshape(4, 2)
                
                # Sample color directly
                sampled_color = self.sample_sticker_color(hsv_img, proj_centers[i], proj_stk_pts, cube_mask, exclusion_mask, sticker_idx=i)
                self.sticker_colors[i] = sampled_color
                self.current_frame_vision[i] = sampled_color


        # --- Step 8: Update tracked points for next frame ---
        inlier_pts3d = good_pts3d[inlier_mask]
        self.frame_count += 1

        # --- Step 8a: Periodic Shi-Tomasi re-seeding ---
        # Every reseed_interval frames (or when points are critically low), merge new image corners
        do_reseed = (self.frame_count % self.reseed_interval == 0) or (len(inlier_pts3d) < 16)
        if do_reseed:
            # Build full visible sticker corner pool for matching
            pool_2d, pool_3d = [], []
            for i, stk in enumerate(self.stickers_3d):
                n_c = R_curr.dot(stk["normal"])
                if np.dot(n_c, look_vector) < 0.15:
                    proj_c, _ = cv2.projectPoints(stk["corners"], self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
                    proj_c = proj_c.reshape(4, 2)
                    for j in range(4):
                        pool_2d.append(proj_c[j])
                        pool_3d.append(stk["corners"][j])

            if len(pool_3d) >= 12:
                pool_2d_arr = np.array(pool_2d, dtype=np.float32)
                pool_3d_arr = np.array(pool_3d, dtype=np.float32)
                new_2d, new_3d = self._seed_corners_from_image(
                    gray, cube_mask, exclusion_mask,
                    pool_2d_arr, pool_3d_arr, match_thresh=20.0
                )
                if new_2d is not None and len(new_2d) >= 12:
                    # Merge: keep existing inliers + add new corners far from existing ones
                    existing_2d = inlier_pts3d  # just a reference
                    merged_2d = list(inlier_pts3d)
                    merged_3d = list(inlier_pts3d)
                    # Rebuild from new seed, keeping 3D mapping
                    inlier_pts3d = new_3d
                    reproj_next, _ = cv2.projectPoints(inlier_pts3d, self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs)
                    reproj_next = reproj_next.reshape(-1, 1, 2).astype(np.float32)
                    # Use detected positions directly (better accuracy than projection)
                    self.lk_pts_2d = new_2d.reshape(-1, 1, 2).astype(np.float32)
                    self.lk_pts_3d = inlier_pts3d
                    self.prev_gray = gray
                    self.active_pts_2d = new_2d
                    self.active_pts_3d = inlier_pts3d
                    return True, self.rvec, self.tvec, self.active_pts_2d

        # --- Step 8b: Standard reproj + subpix refinement ---
        # If active points critically low, replenish from visible sticker corners
        if len(inlier_pts3d) < 16:
            replenished_3d = []
            for i, stk in enumerate(self.stickers_3d):
                n_c = R_curr.dot(stk["normal"])
                if np.dot(n_c, look_vector) < 0.01:
                    for corner_pt in stk["corners"]:
                        replenished_3d.append(corner_pt)
            if len(replenished_3d) >= 12:
                inlier_pts3d = np.array(replenished_3d, dtype=np.float32)

        reproj_next, _ = cv2.projectPoints(
            inlier_pts3d, self.rvec, self.tvec, self.camera_matrix, self.dist_coeffs
        )
        reproj_next = reproj_next.reshape(-1, 1, 2).astype(np.float32)

        try:
            subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.01)
            corners_refined = cv2.cornerSubPix(gray, reproj_next, (7, 7), (-1, -1), subpix_criteria)
            pts_refined_flat = corners_refined.reshape(-1, 2)
            for idx in range(len(pts_refined_flat)):
                gx, gy = int(round(pts_refined_flat[idx][0])), int(round(pts_refined_flat[idx][1]))
                if 0 <= gx < w and 0 <= gy < h:
                    if cube_mask[gy, gx] == 0 or exclusion_mask[gy, gx] > 0:
                        corners_refined[idx] = reproj_next[idx]
            self.lk_pts_2d = corners_refined
        except Exception:
            self.lk_pts_2d = reproj_next

        self.lk_pts_3d = inlier_pts3d
        self.prev_gray = gray
        self.active_pts_2d = self.lk_pts_2d.reshape(-1, 2)
        self.active_pts_3d = inlier_pts3d

        return True, self.rvec, self.tvec, self.active_pts_2d
