import cv2
import numpy as np

class CubeMasker:
    # Customizable parameters via trackbar UI (defaults match production constants)
    # Optimized values based on user's manual tuning results to prevent white charger bleed-in & skin merging
    white_s_max = 59
    white_v_min = 165
    pink_h_min = 138
    pink_h_max = 180
    pink_s_min = 20
    pink_v_min = 60
    expand_ratio = 0.03
    proj_margin = 0

    @classmethod
    def _load_from_config(cls):
        """Load masking parameters from config.json if available. Called once at module import."""
        import os, json
        config_path = os.path.join(os.path.dirname(__file__), "config.json")
        if not os.path.exists(config_path):
            return
        try:
            with open(config_path, "r") as f:
                cfg = json.load(f)
            if "mask_white_s_max"  in cfg: cls.white_s_max   = int(cfg["mask_white_s_max"])
            if "mask_white_v_min"  in cfg: cls.white_v_min   = int(cfg["mask_white_v_min"])
            if "mask_pink_h_min"   in cfg: cls.pink_h_min    = int(cfg["mask_pink_h_min"])
            if "mask_pink_h_max"   in cfg: cls.pink_h_max    = int(cfg["mask_pink_h_max"])
            if "mask_pink_s_min"   in cfg: cls.pink_s_min    = int(cfg["mask_pink_s_min"])
            if "mask_pink_v_min"   in cfg: cls.pink_v_min    = int(cfg["mask_pink_v_min"])
            if "mask_expand_ratio" in cfg: cls.expand_ratio  = float(cfg["mask_expand_ratio"])
            if "mask_proj_margin"  in cfg: cls.proj_margin   = int(cfg["mask_proj_margin"])
            print("[CubeMasker] Loaded mask params from config.json")
        except Exception as e:
            print(f"[CubeMasker] Could not load mask params: {e}")

    @staticmethod
    def get_cube_mask(hsv_img, gray_img, rvec=None, tvec=None, camera_matrix=None, dist_coeffs=None, vertices_3d=None):
        """
        Generates a robust binary mask of the Rubik's cube.
        Under active tracking (rvec/tvec present), it locks the boundary boundary strictly to the 3D projected silhouette
        (Projected Silhouette Clipping) to prevent hands, wrist, or background clutter from bleeding into the mask.
        Under alignment state, it merges nearby color candidates within 1.35x bounding margin of the main component.
        """
        h, w = gray_img.shape[:2]

        # Ensure vertices_3d is defined
        if vertices_3d is None:
            s = 28.0  # half of 56.0mm cube
            vertices_3d = np.array([
                [-s, -s, -s],
                [ s, -s, -s],
                [ s,  s, -s],
                [-s,  s, -s],
                [-s, -s,  s],
                [ s, -s,  s],
                [ s,  s,  s],
                [-s,  s,  s]
            ], dtype=np.float32)

        # Dynamic recovery of calibration parameters from config.json if tracking pose is absent
        is_virtual_pose = False
        if rvec is None or tvec is None or camera_matrix is None:
            is_virtual_pose = True
            import os
            import json
            config_path = os.path.join(os.path.dirname(__file__), "config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r") as f:
                        cfg = json.load(f)
                    f_val = (cfg.get("focal_length_x10", 1970) / 10.0) + 400.0
                    tilt_deg = cfg.get("camera_tilt_x10", 610) / 10.0
                    height_val = (cfg.get("camera_height_x10", 1390) / 10.0) + 50.0
                    tx_val = (cfg.get("cube_x_x10", 2020) / 10.0) - 200.0
                    tz_val = (cfg.get("cube_z_x10", 2000) / 10.0) + 100.0
                    yaw_val = (cfg.get("cube_yaw_x10", 1350) / 10.0) - 180.0
                    
                    camera_matrix = np.array([
                        [float(f_val), 0.0, float(w / 2.0)],
                        [0.0, float(f_val), float(h / 2.0)],
                        [0.0, 0.0, 1.0]
                    ], dtype=np.float32)
                    dist_coeffs = np.zeros((4, 1), dtype=np.float32)
                    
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
                    
                    rvec, _ = cv2.Rodrigues(R_cl)
                    tvec = t_cl.copy()
                except Exception:
                    pass
        
        # 1. Rubik's cube 6 color mask definition
        mask_r1 = cv2.inRange(hsv_img, np.array([0, 80, 50]), np.array([8, 255, 255]))
        mask_r2 = cv2.inRange(hsv_img, np.array([165, 80, 50]), np.array([180, 255, 255]))
        mask_red = cv2.bitwise_or(mask_r1, mask_r2)
        
        mask_orange = cv2.inRange(hsv_img, np.array([9, 100, 50]), np.array([22, 255, 255]))
        mask_yellow = cv2.inRange(hsv_img, np.array([23, 80, 50]), np.array([38, 255, 255]))
        mask_green = cv2.inRange(hsv_img, np.array([39, 80, 50]), np.array([80, 255, 255]))
        mask_blue = cv2.inRange(hsv_img, np.array([81, 80, 50]), np.array([135, 255, 255]))
        
        # Use class-level customizable white saturation bound
        mask_white = cv2.inRange(hsv_img, np.array([0, 0, CubeMasker.white_v_min]), np.array([180, CubeMasker.white_s_max, 255]))
        
        cube_candidates = cv2.bitwise_or(mask_red, mask_orange)
        cube_candidates = cv2.bitwise_or(cube_candidates, mask_yellow)
        cube_candidates = cv2.bitwise_or(cube_candidates, mask_green)
        cube_candidates = cv2.bitwise_or(cube_candidates, mask_blue)
        cube_candidates = cv2.bitwise_or(cube_candidates, mask_white)
        
        # Skin color and pink desk mat rejection masks using customizable class variables
        mask_pink = cv2.inRange(hsv_img, np.array([CubeMasker.pink_h_min, CubeMasker.pink_s_min, CubeMasker.pink_v_min]), np.array([CubeMasker.pink_h_max, 140, 255]))
        mask_skin = cv2.inRange(hsv_img, np.array([0, 25, 30]), np.array([18, 145, 255]))
        
        cube_candidates = cv2.bitwise_and(cube_candidates, cv2.bitwise_not(mask_pink))
        cube_candidates = cv2.bitwise_and(cube_candidates, cv2.bitwise_not(mask_skin))
        
        # Morphological clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cube_candidates = cv2.morphologyEx(cube_candidates, cv2.MORPH_CLOSE, kernel)
        cube_candidates = cv2.morphologyEx(cube_candidates, cv2.MORPH_OPEN, kernel)
        
        # 2. Projected Silhouette Clipping (Locks mask bounds strictly to 3D cube model geometry)
        mask_proj = None
        if rvec is not None and tvec is not None and camera_matrix is not None and vertices_3d is not None:
            dc = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1), dtype=np.float32)
            proj_pts, _ = cv2.projectPoints(vertices_3d, rvec, tvec, camera_matrix, dc)
            proj_pts = proj_pts.reshape(-1, 2)
            
            # Form convex hull of 8 projected 3D vertices (the exact 2D outline of the 3D cube model)
            hull_poly = cv2.convexHull(proj_pts.astype(np.int32))
            
            mask_proj = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask_proj, [hull_poly], 255)
            
            # Apply dynamic dilation margin if customized via UI
            if CubeMasker.proj_margin > 0:
                ksize = CubeMasker.proj_margin * 2 + 1
                margin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
                mask_proj = cv2.dilate(mask_proj, margin_kernel)
            
            # Clip candidate pixels to lie strictly within the 3D projected silhouette
            # BYPASS clipping when in virtual pose mode (calibration/visualizer wait state) to prevent cutting off moving cube
            if not is_virtual_pose:
                cube_candidates = cv2.bitwise_and(cube_candidates, mask_proj)
 
        # 3. Find candidate contours
        contours, _ = cv2.findContours(cube_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(gray_img)
        
        if not contours:
            # Allow mask_proj fallback ONLY under active real-time tracking to prevent tracking drops.
            # Never fallback to virtual pose projection during calibration/visualization.
            if mask_proj is not None and not is_virtual_pose:
                return mask_proj
            return mask
            
        # Determine center anchor point
        cx_target, cy_target = w // 2, h // 2
        dist_threshold = 320 # Loosened distance to 320px for auto-alignment
        if rvec is not None and tvec is not None and camera_matrix is not None:
            dc = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1), dtype=np.float32)
            proj_center, _ = cv2.projectPoints(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), rvec, tvec, camera_matrix, dc)
            proj_center = proj_center.reshape(2)
            cx_target, cy_target = int(proj_center[0]), int(proj_center[1])
            dist_threshold = 380 # Loosened distance to 380px under active tracking
            
        # Find the main body contour (largest component near anchor point)
        main_c = None
        max_area = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < 800: # Loosened from 1000 to 800 to capture smaller parts
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Check center distance
            if np.hypot(cx - cx_target, cy - cy_target) < dist_threshold:
                if area > max_area:
                    max_area = area
                    main_c = c
                    
        # 4. Gather neighbor components within bounding range of main body (customizable ratio)
        valid_pts = []
        if main_c is not None:
            x_m, y_m, w_m, h_m = cv2.boundingRect(main_c)
            expand_w = int(w_m * CubeMasker.expand_ratio)
            expand_h = int(h_m * CubeMasker.expand_ratio)
            bx1, by1 = max(0, x_m - expand_w), max(0, y_m - expand_h)
            bx2, by2 = min(w, x_m + w_m + expand_w), min(h, y_m + h_m + expand_h)
            
            for c in contours:
                area = cv2.contourArea(c)
                if area < 300: # allow smaller parts if close to the main body
                    continue
                M = cv2.moments(c)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # Check bounding box containment
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    valid_pts.append(c.reshape(-1, 2))
                    
        if len(valid_pts) > 0:
            all_pts = np.vstack(valid_pts)
            
            # If tracking, verify color mask coverage over projection silhouette
            if mask_proj is not None and not is_virtual_pose:
                color_mask_area = len(all_pts)
                proj_mask_area = np.sum(mask_proj > 0)
                # If color detection falls below 35% of 3D projection (e.g. high occlusion/shadows),
                # fallback directly to the 3D projected silhouette mask to prevent tracking losses
                if color_mask_area < proj_mask_area * 0.35:
                    return mask_proj
                    
            hull = cv2.convexHull(all_pts)
            cv2.drawContours(mask, [hull], -1, 255, -1)
        else:
            # Fallback
            if mask_proj is not None and not is_virtual_pose:
                return mask_proj
            
        return mask

# Auto-load mask params from config.json on import
CubeMasker._load_from_config()

