import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

def analyze_capillary_flow(video_path):
    # --- 1. SETUP ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open '{video_path}'")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or np.isnan(fps): fps = 30.0

    # Output Video
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter('tracked_output.mp4', fourcc, fps, (frame_width, frame_height))

    ret, first_frame = cap.read()
    if not ret: return
    
    # Convert to grayscale for template matching
    gray_first = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

    print("\n--- INSTRUCTIONS (Read Carefully) ---")
    
    # 1. SELECT ANCHOR
    print("1. SELECT ANCHOR: Draw a box around a DISTINCT MARK on the tube/ruler that stays static relative to the tube.")
    print("   (e.g., A specific number like '5', or a scratch on the glass).")
    cv2.namedWindow("Select Anchor", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Select Anchor", cv2.WND_PROP_TOPMOST, 1)
    
    try:
        anchor_roi = cv2.selectROI("Select Anchor", first_frame, showCrosshair=True)
    except: return
    cv2.destroyWindow("Select Anchor")
    cv2.waitKey(1)
    
    # 2. SELECT MENISCUS
    print("2. SELECT LIQUID: Draw a box around the MENISCUS (the top curve of the water).")
    print("   Make sure the box contains the liquid edge clearly.")
    cv2.namedWindow("Select Liquid", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Select Liquid", cv2.WND_PROP_TOPMOST, 1)
    
    try:
        meniscus_roi = cv2.selectROI("Select Liquid", first_frame, showCrosshair=True)
    except: return
    cv2.destroyWindow("Select Liquid")
    cv2.waitKey(1)

    # 3. CALIBRATION
    print("3. CALIBRATION: Draw box for scale (e.g. 10mm).")
    try:
        scale_roi = cv2.selectROI("Select Scale", first_frame, showCrosshair=True)
    except: return
    cv2.destroyWindow("Select Scale")
    cv2.waitKey(1)

    try:
        real_dist = float(input("Enter real distance of ruler box (mm) [10]: ") or 10.0)
    except: real_dist = 10.0

    pixels_per_mm = scale_roi[3] / real_dist
    print(f"Calibration: {pixels_per_mm:.2f} px/mm")

    # PREPARE TEMPLATES
    xa, ya, wa, ha = anchor_roi
    xm, ym, wm, hm = meniscus_roi
    
    anchor_template = gray_first[ya:ya+ha, xa:xa+wa]
    meniscus_template = gray_first[ym:ym+hm, xm:xm+wm]

    # --- 2. PROCESSING LOOP ---
    positions_mm = []
    times_sec = []
    
    # Track the current position of boxes
    curr_anchor_box = (xa, ya, wa, ha)
    curr_meniscus_box = (xm, ym, wm, hm)
    
    # Initial vertical distance (Start reference)
    initial_pixel_dist = (ym + hm/2) - (ya + ha/2) 
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    
    print("\nProcessing... (This method cancels out camera shake)")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # --- TRACK ANCHOR ---
        # Search area: Look around the previous position (optimization)
        search_margin = 50 
        xa, ya, wa, ha = curr_anchor_box
        
        # Define search region (safe bounds)
        y_start = max(0, ya - search_margin)
        y_end = min(gray.shape[0], ya + ha + search_margin)
        x_start = max(0, xa - search_margin)
        x_end = min(gray.shape[1], xa + wa + search_margin)
        
        search_img = gray[y_start:y_end, x_start:x_end]
        
        # Match Template
        res_a = cv2.matchTemplate(search_img, anchor_template, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc_a = cv2.minMaxLoc(res_a)
        
        # Update Anchor Position (Global coordinates)
        new_xa = x_start + max_loc_a[0]
        new_ya = y_start + max_loc_a[1]
        curr_anchor_box = (new_xa, new_ya, wa, ha)
        
        # --- TRACK MENISCUS ---
        xm, ym, wm, hm = curr_meniscus_box
        
        y_start_m = max(0, ym - search_margin)
        y_end_m = min(gray.shape[0], ym + hm + search_margin)
        x_start_m = max(0, xm - search_margin)
        x_end_m = min(gray.shape[1], xm + wm + search_margin)
        
        search_img_m = gray[y_start_m:y_end_m, x_start_m:x_end_m]
        
        res_m = cv2.matchTemplate(search_img_m, meniscus_template, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc_m = cv2.minMaxLoc(res_m)
        
        new_xm = x_start_m + max_loc_m[0]
        new_ym = y_start_m + max_loc_m[1]
        curr_meniscus_box = (new_xm, new_ym, wm, hm)
        
        # --- CALCULATE RELATIVE DISTANCE ---
        # Center of anchor vs Center of Meniscus
        anchor_center_y = new_ya + ha/2
        meniscus_center_y = new_ym + hm/2
        
        # Distance between them
        current_pixel_dist = meniscus_center_y - anchor_center_y
        
        # Change in distance relative to start
        # (inverted because Y is down in images, but we want 'up' movement to be positive)
        # Actually, simpler: just track how much the GAP changed.
        # If meniscus moves UP (smaller Y) and anchor stays, distance decreases (if anchor is below).
        
        displacement_pixel = initial_pixel_dist - current_pixel_dist
        height_mm = displacement_pixel / pixels_per_mm
        
        times_sec.append(frame_idx / fps)
        positions_mm.append(height_mm)
        
        # --- VISUALIZE ---
        # Draw Anchor (Blue)
        cv2.rectangle(frame, (new_xa, new_ya), (new_xa+wa, new_ya+ha), (255, 0, 0), 2)
        # Draw Meniscus (Green)
        cv2.rectangle(frame, (new_xm, new_ym), (new_xm+wm, new_ym+hm), (0, 255, 0), 2)
        
        out.write(frame)
        cv2.imshow("Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # SAVE DATA
    if len(positions_mm) > 5:
        with open("capillary_data.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Time", "Height_mm"])
            for t, h in zip(times_sec, positions_mm):
                writer.writerow([t, h])
        
        plt.plot(times_sec, positions_mm)
        plt.title("Corrected Capillary Rise (Relative Tracking)")
        plt.show()

if __name__ == "__main__":
    analyze_capillary_flow('video3.mp4')