import cv2
import os
from PIL import Image
import numpy as np
from collections import deque # 引入deque用于高效处理固定长度的滑动窗口

# --- 常量定义 ---
MASK_DIR = '/root/sam2/masks_mediapipe'  # 【请修改】输入掩码文件夹路径
VIDEO_OUTPUT_PATH = '/root/sam2/output_video_with_statemachine_v5_en.mp4'  # 输出视频文件路径已更新
FRAME_RATE = 30  # 输出视频的帧率

# 手部角色定义 (根据您的 obj_id 和实际左右手对应关系进行配置)
ACTIVE_HAND_OBJ_ID = 1  # 执行点击动作的手的对象ID (例如，用户的左手)
TARGET_HAND_OBJ_ID = 2  # 被点击的目标手对象ID (例如，用户的右手)


# 滑动窗口与历史数据
WINDOW_SIZE = 5  # 用于is_hand_stationary判断的窗口大小 (原IoU逻辑用)
HISTORY_LENGTH = 10  # 用于新状态机存储历史关键点/距离的帧数
SMOOTHING_WINDOW_SIZE = 3 # 用于坐标平滑的窗口大小

# 手部静止判断 (可用于判断目标手是否稳定)
STATIONARY_THRESHOLD_MASK_DIFF = 2.0  # 基于掩码差异的静止阈值
STATIONARY_THRESHOLD_CENTROID_MOVE = 6.0 # 基于质心移动的静止阈值 (像素), 进一步降低以适应快速点击时目标手的微动
TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR = 3 # 用于判断目标手稳定性的历史窗口长度除数 (HISTORY_LENGTH / THIS_VALUE)

# 状态机核心参数 (这些参数需要根据您的视频分辨率、手的大小和具体场景仔细调整)
CONTACT_DISTANCE_THRESHOLD = 170  # 增大接触距离阈值，适应快速点击
APPROACH_SPEED_THRESHOLD = 0.3   # 降低接近速度阈值，允许更小的距离变化
MIN_CONSECUTIVE_APPROACH_FRAMES = 1 # 只需连续1帧接近即可
CONTACT_DURATION_MIN_FRAMES = 1  # 接触状态至少持续的帧数
CONTACT_DURATION_MAX_FRAMES = 6  # 放宽最大接触帧数，适应快速点击
CLICK_COOLDOWN_FRAMES = int(FRAME_RATE * 0.18)  # 冷却时间缩短，提升连续点击响应
RETRACTION_DISTANCE_INCREASE_THRESHOLD = 1.0 # 撤回判据更灵敏
MERGE_CLICK_FRAME_WINDOW = 10  # 合并点击的帧窗口，n帧内只算一次点击

# 指尖检测相关参数 (这些也需要仔细调整!)
FINGERTIP_CONTOUR_MIN_AREA = 60   # 手部轮廓的最小像素面积, 稍降低
FINGERTIP_MAX_COUNT = 1           # 主要检测的指尖数量
FINGERTIP_DEFECT_MIN_DEPTH = 30    # 凸缺陷的最小深度 (像素值), 稍降低
FINGERTIP_DEFECT_MAX_ANGLE_DEG = 80 # 形成指尖的凹陷角度上限（度数）, 稍放宽

# --- 全局状态变量 (用于新的状态机) ---
g_interaction_state = {
    "phase": "IDLE",  # IDLE, APPROACHING, CONTACT, CLICKED, COOLDOWN
    "history_fingertip_active_raw": deque(maxlen=HISTORY_LENGTH), # 存储原始坐标
    "history_target_centroid_raw": deque(maxlen=HISTORY_LENGTH),  # 存储原始坐标
    "history_distance": deque(maxlen=HISTORY_LENGTH),
    "contact_start_frame": -1,
    "contact_sustained_frames": 0,
    "last_click_detected_at_frame": -float('inf'),
    "current_fingertip_active_display": None,
    "current_target_centroid_display": None,
    "last_action_text": ""
}

# --- 辅助函数 ---
def smooth_coordinates(coord_history_deque, window_size=SMOOTHING_WINDOW_SIZE):
    """对坐标历史进行简单移动平均平滑处理。"""
    if not coord_history_deque or len(coord_history_deque) < 1: # 至少需要一个点
        return coord_history_deque[-1] if coord_history_deque else None

    # 提取最近 window_size 个有效坐标，如果不足则用所有可用的
    effective_window_size = min(window_size, len(coord_history_deque))
    recent_coords = [c for c in list(coord_history_deque)[-effective_window_size:] if c is not None]
    
    if not recent_coords:
        # 如果窗口内全是None, 但历史不为空，尝试返回历史中最后一个非None点
        non_none_history = [c for c in coord_history_deque if c is not None]
        return non_none_history[-1] if non_none_history else None

    sum_x = sum(c[0] for c in recent_coords)
    sum_y = sum(c[1] for c in recent_coords)
    count = len(recent_coords)
    
    return (int(sum_x / count), int(sum_y / count)) if count > 0 else None


def is_target_hand_stationary_by_centroid(centroid_history_raw_deque, threshold=STATIONARY_THRESHOLD_CENTROID_MOVE):
    """通过平滑后的质心在历史窗口内的移动距离判断目标手是否静止。"""
    # 使用更短的窗口判断目标手的瞬时稳定性
    # HISTORY_LENGTH // TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR
    # 例如，如果 HISTORY_LENGTH = 10, TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR = 3, 则窗口约为3帧
    # 至少需要2帧数据来比较
    min_frames_for_stationary_check = max(2, HISTORY_LENGTH // TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR)

    if len(centroid_history_raw_deque) < min_frames_for_stationary_check:
        return False # 数据不足，保守地认为非静止 (或True，取决于业务逻辑，此处设为False更严格)
    
    points_to_compare_raw = [c for c in list(centroid_history_raw_deque)[-min_frames_for_stationary_check:] if c is not None]
    if len(points_to_compare_raw) < 2: # 需要至少两个有效点才能比较
        return False

    # 平滑这个短窗口的起始点和结束点
    # 注意：这里的平滑是基于 points_to_compare_raw 这个子列表，而不是整个 centroid_history_raw_deque
    # 为了简化，直接取这个短窗口的第一个和最后一个有效点进行比较（不进行额外平滑，因为窗口已经很短）
    # 如果要平滑，应传入一个只包含这几个点的deque给smooth_coordinates
    centroid_start_raw = points_to_compare_raw[0]
    centroid_end_raw = points_to_compare_raw[-1]
    
    # 或者，使用平滑函数对这两个点进行平滑（如果它们是从更长的历史中提取的）
    # 由于points_to_compare_raw本身就很短，直接比較原始点可能也可以，或者各自用极小的窗口平滑
    # 为了逻辑一致性，我们假设smooth_coordinates能处理短deque
    
    # 为简化，我们还是基于原始点判断（因为窗口本身就短了）
    # 如果需要更精细的平滑，这里的逻辑需要调整
    # centroid_start_smoothed = smooth_coordinates(deque([points_to_compare_raw[0]], maxlen=1))
    # centroid_end_smoothed = smooth_coordinates(deque([points_to_compare_raw[-1]], maxlen=1))
    # 上述平滑意义不大，直接用原始点

    distance_moved = calculate_point_distance(centroid_start_raw, centroid_end_raw)
    return distance_moved < threshold


def safe_calculate_centroid(mask_array):
    if mask_array is None or not np.any(mask_array): return None
    if mask_array.dtype != np.uint8: mask_array = mask_array.astype(np.uint8)
    M = cv2.moments(mask_array)
    if M["m00"] == 0: return None
    try:
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    except ZeroDivisionError: return None

def angle_between_points(p_start, p_far, p_end):
    vec_a = np.array(p_start) - np.array(p_far)
    vec_b = np.array(p_end) - np.array(p_far)
    dot_product = np.dot(vec_a, vec_b)
    mag_a = np.linalg.norm(vec_a)
    mag_b = np.linalg.norm(vec_b)
    if mag_a * mag_b == 0: return np.pi
    return np.arccos(np.clip(dot_product / (mag_a * mag_b), -1.0, 1.0))

def find_fingertips_from_mask(hand_mask, max_fingers=FINGERTIP_MAX_COUNT,
                            min_area=FINGERTIP_CONTOUR_MIN_AREA,
                            min_depth=FINGERTIP_DEFECT_MIN_DEPTH,
                            max_angle_deg=FINGERTIP_DEFECT_MAX_ANGLE_DEG):
    # 1. 掩码预处理：形态学开闭运算+中值滤波，平滑边缘，去除噪点
    if hand_mask is None or not np.any(hand_mask): return []
    if hand_mask.dtype != np.uint8: hand_mask = hand_mask.astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_CLOSE, kernel)
    hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_OPEN, kernel)
    hand_mask = cv2.medianBlur(hand_mask, 5)
    # 2. 轮廓检测
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return []
    hand_contour = max(contours, key=cv2.contourArea, default=None)
    if hand_contour is None or cv2.contourArea(hand_contour) < min_area: return []
    epsilon = 0.008 * cv2.arcLength(hand_contour, True)
    approx_contour = cv2.approxPolyDP(hand_contour, epsilon, True)
    if len(approx_contour) < 3: return []
    candidate_fingertips = []
    try:
        hull_indices = cv2.convexHull(approx_contour, returnPoints=False)
        if len(hull_indices) > 3 and len(approx_contour) > 3:
            defects = cv2.convexityDefects(approx_contour, hull_indices)
            if defects is not None:
                for i in range(defects.shape[0]):
                    s_idx, e_idx, f_idx, d_fixed = defects[i, 0]
                    actual_depth = d_fixed / 256.0
                    start_pt, end_pt, far_pt = tuple(approx_contour[s_idx][0]), tuple(approx_contour[e_idx][0]), tuple(approx_contour[f_idx][0])
                    if actual_depth > min_depth and np.degrees(angle_between_points(start_pt, far_pt, end_pt)) < max_angle_deg:
                        candidate_fingertips.extend([start_pt, end_pt])
    except cv2.error: pass
    if not candidate_fingertips:
        try:
            hull_points = cv2.convexHull(approx_contour, returnPoints=True)
            if hull_points is not None: candidate_fingertips.extend([tuple(p[0]) for p in hull_points])
        except cv2.error: pass
    if not candidate_fingertips and len(hand_contour)>0: 
        candidate_fingertips.append(tuple(hand_contour[hand_contour[:, :, 1].argmin()][0]))
    # 3. 指尖排序优化：优先选取距离质心最远的点
    if candidate_fingertips:
        centroid = safe_calculate_centroid(hand_mask)
        if centroid is not None:
            candidate_fingertips = sorted(list(set(candidate_fingertips)), key=lambda p: -((p[0]-centroid[0])**2 + (p[1]-centroid[1])**2))
        else:
            candidate_fingertips = sorted(list(set(candidate_fingertips)), key=lambda p: p[1])
        return candidate_fingertips[:max_fingers]
    return []

def calculate_point_distance(p1, p2):
    if p1 is None or p2 is None: return float('inf')
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_vector_direction(p_start, p_end):
    if p_start is None or p_end is None:
        return None
    vec = np.array([p_end[0] - p_start[0], p_end[1] - p_start[1]])
    norm = np.linalg.norm(vec)
    if norm == 0:
        return None
    return vec / norm

def are_trends_similar(history_fingertip, history_centroid, window=3, angle_threshold_deg=45):
    # 取最近window+1帧，计算运动方向
    if len(history_fingertip) < window+1 or len(history_centroid) < window+1:
        return False
    # 取最近window+1个非None点
    fingertip_points = [c for c in list(history_fingertip)[-window-1:] if c is not None]
    centroid_points = [c for c in list(history_centroid)[-window-1:] if c is not None]
    if len(fingertip_points) < 2 or len(centroid_points) < 2:
        return False
    # 只取首尾
    vec_f = calculate_vector_direction(fingertip_points[0], fingertip_points[-1])
    vec_c = calculate_vector_direction(centroid_points[0], centroid_points[-1])
    if vec_f is None or vec_c is None:
        return False
    dot = np.dot(vec_f, vec_c)
    dot = np.clip(dot, -1.0, 1.0)
    angle = np.arccos(dot) * 180 / np.pi
    return angle < angle_threshold_deg

def main():
    global g_interaction_state
    click_count = 0
    last_merged_click_frame = -float('inf')
    os.makedirs(os.path.dirname(VIDEO_OUTPUT_PATH), exist_ok=True)
    if not os.path.isdir(MASK_DIR):
        print(f"Error: Mask directory '{MASK_DIR}' not found.")
        return
    all_mask_files = [f for f in os.listdir(MASK_DIR) if f.endswith('.png')]
    if not all_mask_files:
        print(f"Error: No PNG mask files found in directory '{MASK_DIR}'.")
        return
    all_mask_files.sort(key=lambda x: (int(x.split('_')[1]), int(x.split('_')[3].split('.')[0])))
    try:
        with Image.open(os.path.join(MASK_DIR, all_mask_files[0])) as img:
            frame_width, frame_height = img.size
    except Exception as e:
        print(f"Error: Could not read sample mask file: {e}")
        return
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, FRAME_RATE, (frame_width, frame_height))
    frames_data = {}
    for fn in all_mask_files:
        try:
            parts = fn.split('_'); frame_idx, obj_id = int(parts[1]), int(parts[3].split('.')[0])
            if frame_idx not in frames_data: frames_data[frame_idx] = {}
            frames_data[frame_idx][obj_id] = os.path.join(MASK_DIR, fn)
        except: print(f"Warning: Could not parse filename '{fn}'. Skipping.")

    for current_frame_idx in sorted(frames_data.keys()):
        frame_paths = frames_data[current_frame_idx]
        active_mask_arr, target_mask_arr = None, None
        if ACTIVE_HAND_OBJ_ID in frame_paths:
            try:
                with Image.open(frame_paths[ACTIVE_HAND_OBJ_ID]) as img: active_mask_arr = np.array(img)
            except: print(f"Warning: Frame {current_frame_idx} Active Hand (ID: {ACTIVE_HAND_OBJ_ID}) mask load failed.")
        if TARGET_HAND_OBJ_ID in frame_paths:
            try:
                with Image.open(frame_paths[TARGET_HAND_OBJ_ID]) as img: target_mask_arr = np.array(img)
            except: print(f"Warning: Frame {current_frame_idx} Target Hand (ID: {TARGET_HAND_OBJ_ID}) mask load failed.")

        state = g_interaction_state
        raw_target_centroid = safe_calculate_centroid(target_mask_arr)
        raw_active_fingertips = find_fingertips_from_mask(active_mask_arr)
        raw_selected_fingertip = raw_active_fingertips[0] if raw_active_fingertips else None

        state["history_target_centroid_raw"].append(raw_target_centroid)
        state["history_fingertip_active_raw"].append(raw_selected_fingertip)

        smoothed_target_centroid = smooth_coordinates(state["history_target_centroid_raw"])
        smoothed_selected_fingertip = smooth_coordinates(state["history_fingertip_active_raw"])

        state["current_target_centroid_display"] = smoothed_target_centroid 
        state["current_fingertip_active_display"] = smoothed_selected_fingertip 

        # --- 优化后的点击检测逻辑 ---
        is_in_cooldown = current_frame_idx < state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES
        current_distance = None
        if smoothed_selected_fingertip and smoothed_target_centroid:
            current_distance = calculate_point_distance(smoothed_selected_fingertip, smoothed_target_centroid)
        else:
            state["phase"] = "IDLE"
            state["last_action_text"] = "Keypoints Lost"

        # 只要满足距离和接触帧数条件，且运动趋势一致，才判定点击
        trends_similar = are_trends_similar(state["history_fingertip_active_raw"], state["history_target_centroid_raw"], window=3, angle_threshold_deg=45)
        if is_in_cooldown:
            state["phase"] = "COOLDOWN"
            cooldown_remaining = (state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES) - current_frame_idx
            state["last_action_text"] = f"Cooldown... ({cooldown_remaining}f)"
        elif current_distance is not None and current_distance <= CONTACT_DISTANCE_THRESHOLD and trends_similar:
            if state["phase"] != "CONTACT":
                state["contact_start_frame"] = current_frame_idx
                state["contact_sustained_frames"] = 1
                state["phase"] = "CONTACT"
                state["last_action_text"] = "Contact?"
            else:
                state["contact_sustained_frames"] += 1
                state["last_action_text"] = f"In Contact ({state['contact_sustained_frames']}f)"
            # 合并点击：如果本次点击在上次点击后3帧内，则不计数，只重置last_merged_click_frame
            if CONTACT_DURATION_MIN_FRAMES <= state["contact_sustained_frames"] <= CONTACT_DURATION_MAX_FRAMES:
                if current_frame_idx - last_merged_click_frame >= MERGE_CLICK_FRAME_WINDOW:
                    action_hand_name_en = "Left Hand" if ACTIVE_HAND_OBJ_ID == 1 else "Right Hand"
                    target_hand_name_en = "Right Hand" if TARGET_HAND_OBJ_ID == 2 else "Left Hand"
                    if ACTIVE_HAND_OBJ_ID == TARGET_HAND_OBJ_ID : target_hand_name_en = "Same Hand"
                    print(f"Frame {current_frame_idx}: {action_hand_name_en}(ID:{ACTIVE_HAND_OBJ_ID}) clicks {target_hand_name_en}(ID:{TARGET_HAND_OBJ_ID}) >>> DETECTED! <<<")
                    state["phase"] = "CLICKED"
                    state["last_click_detected_at_frame"] = current_frame_idx
                    state["last_action_text"] = "Click Detected!"
                    click_count += 1
                    last_merged_click_frame = current_frame_idx
                else:
                    # 在合并窗口内，只重置last_merged_click_frame，不增加计数
                    last_merged_click_frame = current_frame_idx
                    state["phase"] = "CLICKED"
                    state["last_click_detected_at_frame"] = current_frame_idx
                    state["last_action_text"] = "Click Merged"
        else:
            state["phase"] = "IDLE"
            state["last_action_text"] = ""

        display_frame_gray = np.zeros((frame_height, frame_width), dtype=np.uint8)
        if active_mask_arr is not None: display_frame_gray = np.maximum(display_frame_gray, active_mask_arr)
        if target_mask_arr is not None: display_frame_gray = np.maximum(display_frame_gray, target_mask_arr) 
        output_bgr = cv2.cvtColor(display_frame_gray, cv2.COLOR_GRAY2BGR)
        if active_mask_arr is not None: output_bgr[active_mask_arr > 0] = [100, 100, 255]
        if target_mask_arr is not None: output_bgr[target_mask_arr > 0] = [255, 100, 100]
        vis_fingertip = state["current_fingertip_active_display"]
        vis_target_centroid = state["current_target_centroid_display"]
        if vis_fingertip:
            cv2.circle(output_bgr, vis_fingertip, 7, (0, 255, 255), -1)
            cv2.putText(output_bgr, "F", (vis_fingertip[0] + 8, vis_fingertip[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        if vis_target_centroid:
            cv2.circle(output_bgr, vis_target_centroid, 7, (0, 255, 0), -1)
            cv2.putText(output_bgr, "T", (vis_target_centroid[0] + 8, vis_target_centroid[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        if vis_fingertip and vis_target_centroid:
            cv2.line(output_bgr, vis_fingertip, vis_target_centroid, (255, 255, 0), 1)
            dist_text = f"D: {calculate_point_distance(vis_fingertip, vis_target_centroid):.1f}"
            cv2.putText(output_bgr, dist_text, (frame_width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(output_bgr, state["last_action_text"], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(output_bgr, f"Phase: {state['phase']}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(output_bgr, f"Total Clicks: {click_count}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)  # 新增：显示点击总数
        video_writer.write(output_bgr)
    video_writer.release()
    print(f"Video with state machine, smoothing, and English text saved to: {VIDEO_OUTPUT_PATH}")

if __name__ == '__main__':
    main()
