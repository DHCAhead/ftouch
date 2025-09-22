import cv2
import os
import argparse
import numpy as np
from collections import deque
import mediapipe as mp
from utils import (
    smooth_coordinates, is_target_stationary_by_centroid, calculate_point_distance,
    calculate_velocity, calculate_velocity_magnitude, calculate_cosine_similarity,
    calculate_direction_to_target, is_distance_decreasing, is_distance_increasing
)

# --- 默认常量定义 ---
DEFAULT_VIDEO_PATH = '/root/sam2/videos/input.mp4'  # 默认输入视频路径
FRAME_RATE = 30  # 输出视频的帧率

# 根据命令行参数设置的全局变量（在main函数中设置）
VIDEO_INPUT_PATH = None
VIDEO_OUTPUT_PATH = None

# 手部角色定义
LEFT_HAND_LABEL = "Left"   # 左手为点击手
RIGHT_HAND_LABEL = "Right" # 右手为被点击手

# MediaPipe 手部关键点定义
# 左手关键点 8 (食指指尖) 作为点击点
LEFT_HAND_CLICK_POINT = 8

# 右手手指关键点定义 (用于构建手指中轴线)
FINGER_LANDMARKS = {
    "thumb": [1, 2, 3, 4],      # 拇指
    "index": [5, 6, 7, 8],      # 食指  
    "middle": [9, 10, 11, 12],  # 中指
    "ring": [13, 14, 15, 16],   # 无名指
    "pinky": [17, 18, 19, 20]   # 小指
}

FINGER_NAMES_EN = {
    "thumb": "Thumb",
    "index": "Index", 
    "middle": "Middle",
    "ring": "Ring",
    "pinky": "Pinky"
}

# 滑动窗口与历史数据
WINDOW_SIZE = 5  # 用于判断的窗口大小
HISTORY_LENGTH = 10  # 用于状态机存储历史关键点/距离的帧数
SMOOTHING_WINDOW_SIZE = 3 # 用于坐标平滑的窗口大小

# 手指中轴线相关参数
CENTERLINE_SAMPLE_POINTS = 4  # 从手指中轴线采样的关键点数量

# 手部静止判断
STATIONARY_THRESHOLD_CENTROID_MOVE = 8.0 # 基于质心移动的静止阈值 (像素)
TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR = 3 # 用于判断目标手稳定性的历史窗口长度除数

# 状态机核心参数 (三阶段点击检测: 接近->接触->撤离)
# 第1阶段：接近 (Approach)
APPROACH_MIN_FRAMES = 2  # 接近阶段至少持续的帧数
APPROACH_ALIGNMENT_THRESHOLD = 0.4  # 速度方向与指向目标方向的余弦相似度阈值
APPROACH_DISTANCE_DECREASE_RATIO = 0.95  # 距离减小的比例阈值

# 第2阶段：接触 (Contact/Click)
CONTACT_DISTANCE_THRESHOLD = 50  # 接触距离阈值，针对手指调整
CONTACT_MIN_FRAMES = 1  # 接触状态至少持续的帧数
CONTACT_MAX_FRAMES = 8  # 接触状态最多持续的帧数
SPEED_REDUCTION_THRESHOLD = 0.2  # 速度骤减阈值

# 第3阶段：撤离 (Retreat)
RETREAT_MIN_FRAMES = 1  # 撤离阶段至少持续的帧数
RETREAT_DISTANCE_INCREASE_RATIO = 1.05  # 距离增大的比例阈值
RETREAT_DIRECTION_THRESHOLD = -0.1  # 撤离方向与接近方向的余弦相似度阈值
RETREAT_GRACE_FRAMES = 3  # 撤离阶段允许距离继续减小的宽限帧数
RETREAT_MIN_DISTANCE_FOR_CLICK = 30  # 如果距离小于此值，可以仅基于方向判断点击

# 通用参数
CLICK_COOLDOWN_FRAMES = int(FRAME_RATE * 0.5)  # 冷却时间，0.5秒避免重复检测
VELOCITY_CALCULATION_WINDOW = 3  # 计算速度的滑动窗口大小
MERGE_CLICK_FRAME_WINDOW = 10  # 合并点击的帧窗口

# --- 全局状态变量 (用于三阶段状态机) ---
g_interaction_state = {
    "phase": "IDLE",  # IDLE, APPROACH, CONTACT, RETREAT, COOLDOWN
    "history_left_hand_click_point_raw": deque(maxlen=HISTORY_LENGTH),
    "history_target_finger_centerline_point_raw": deque(maxlen=HISTORY_LENGTH),
    "history_distance": deque(maxlen=HISTORY_LENGTH),
    "history_left_hand_velocity": deque(maxlen=VELOCITY_CALCULATION_WINDOW),
    
    # 阶段状态追踪
    "approach_start_frame": -1,
    "approach_sustained_frames": 0,
    "approach_avg_velocity": None,
    "approach_direction": None,
    
    "contact_start_frame": -1,
    "contact_sustained_frames": 0,
    "min_distance_in_contact": float('inf'),
    
    "retreat_start_frame": -1,
    "retreat_sustained_frames": 0,
    
    "last_click_detected_at_frame": -float('inf'),
    "current_left_hand_click_point_display": None,
    "current_target_finger_centerline_point_display": None,
    "current_target_finger_name": None,
    "last_action_text": "",
    "last_recent_click_frame": -1
}

def extract_finger_centerlines(hand_landmarks, image_width, image_height):
    """
    从右手关键点中提取各个手指的中轴线点
    返回字典：{finger_name: centerline_point}
    """
    finger_centerlines = {}
    
    if hand_landmarks is None:
        return finger_centerlines
    
    for finger_name, landmark_indices in FINGER_LANDMARKS.items():
        # 获取手指的所有关键点
        finger_points = []
        for idx in landmark_indices:
            landmark = hand_landmarks.landmark[idx]
            x = int(landmark.x * image_width)
            y = int(landmark.y * image_height)
            finger_points.append((x, y))
        
        if len(finger_points) >= 2:
            # 计算手指中轴线的中点（使用第2和第3个关键点的平均值）
            if len(finger_points) >= 3:
                # 使用中间两个关键点的平均位置作为中轴线代表点
                mid_idx1 = len(finger_points) // 2 - 1
                mid_idx2 = len(finger_points) // 2
                centerline_point = (
                    int((finger_points[mid_idx1][0] + finger_points[mid_idx2][0]) / 2),
                    int((finger_points[mid_idx1][1] + finger_points[mid_idx2][1]) / 2)
                )
            else:
                # 如果只有两个点，取平均值
                centerline_point = (
                    int((finger_points[0][0] + finger_points[1][0]) / 2),
                    int((finger_points[0][1] + finger_points[1][1]) / 2)
                )
            
            finger_centerlines[finger_name] = centerline_point
    
    return finger_centerlines

def get_closest_finger_to_left_hand(finger_centerlines, left_hand_click_point):
    """
    从所有手指中找到距离左手点击点最近的手指
    返回 (finger_name, centerline_point, distance)
    """
    if not finger_centerlines or left_hand_click_point is None:
        return None, None, float('inf')
    
    min_distance = float('inf')
    closest_finger = None
    closest_point = None
    
    for finger_name, centerline_point in finger_centerlines.items():
        distance = calculate_point_distance(centerline_point, left_hand_click_point)
        if distance < min_distance:
            min_distance = distance
            closest_finger = finger_name
            closest_point = centerline_point
    
    return closest_finger, closest_point, min_distance

def extract_left_hand_click_point(hand_landmarks, image_width, image_height):
    """
    从左手关键点中提取点击点（关键点8 - 食指指尖）
    """
    if hand_landmarks is None:
        return None
    
    landmark = hand_landmarks.landmark[LEFT_HAND_CLICK_POINT]
    x = int(landmark.x * image_width)
    y = int(landmark.y * image_height)
    return (x, y)



def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='MediaPipe-based finger click detection')
    parser.add_argument('--input', type=str, default=DEFAULT_VIDEO_PATH,
                       help='Input video path (use "camera" or "0" for webcam)')
    parser.add_argument('--output', type=str, default='/root/sam2/output_video/finger_click.mp4',
                       help='Output video path (ignored when using camera)')
    parser.add_argument('--camera-id', type=int, default=0,
                       help='Camera device ID (default: 0)')
    parser.add_argument('--save-camera', action='store_true',
                       help='Save camera output to video file')
    return parser.parse_args()

def main():
    global g_interaction_state, VIDEO_INPUT_PATH, VIDEO_OUTPUT_PATH
    
    # 解析命令行参数
    args = parse_arguments()
    
    # 判断是否使用摄像头
    use_camera = args.input.lower() in ['camera', 'cam', '0'] or args.input.isdigit()
    
    if use_camera:
        camera_id = int(args.input) if args.input.isdigit() else args.camera_id
        VIDEO_INPUT_PATH = f"Camera {camera_id}"
        VIDEO_OUTPUT_PATH = args.output if args.save_camera else None
    else:
        VIDEO_INPUT_PATH = args.input
        VIDEO_OUTPUT_PATH = args.output
    
    click_count = 0
    finger_click_stats = {finger: 0 for finger in FINGER_NAMES_EN.keys()}
    
    # 打印配置信息
    print("=== MediaPipe-based Finger Click Detection Configuration ===")
    if use_camera:
        print(f"Input Source: Camera (ID: {camera_id})")
        print(f"Real-time Detection: Enabled")
        if VIDEO_OUTPUT_PATH:
            print(f"Output Video Path: {VIDEO_OUTPUT_PATH}")
        else:
            print("Output Video: Disabled (real-time only)")
    else:
        print(f"Input Video Path: {VIDEO_INPUT_PATH}")
        print(f"Output Video Path: {VIDEO_OUTPUT_PATH}")
    print(f"Left Hand Click Point: Landmark {LEFT_HAND_CLICK_POINT} (食指指尖)")
    print(f"Right Hand Target Fingers: {list(FINGER_NAMES_EN.values())}")
    print(f"Stage 1 - Approach: alignment_threshold={APPROACH_ALIGNMENT_THRESHOLD}")
    print(f"Stage 2 - Contact: distance_threshold={CONTACT_DISTANCE_THRESHOLD}, min_frames={CONTACT_MIN_FRAMES}, max_frames={CONTACT_MAX_FRAMES}")
    print(f"Stage 3 - Retreat: immediate click detection upon entering retreat stage")
    print(f"Cooldown: {CLICK_COOLDOWN_FRAMES} frames ({CLICK_COOLDOWN_FRAMES/FRAME_RATE:.2f}s)")
    if use_camera:
        print("Press 'q' to quit, 'r' to reset statistics")
    print("=" * 70)
    
    if VIDEO_OUTPUT_PATH:
        os.makedirs(os.path.dirname(VIDEO_OUTPUT_PATH), exist_ok=True)
    
    # 检查输入源
    if use_camera:
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open camera with ID: {camera_id}")
            return
        # 设置摄像头属性
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    else:
        if not os.path.isfile(VIDEO_INPUT_PATH):
            print(f"Error: Input video file '{VIDEO_INPUT_PATH}' not found.")
            return
        cap = cv2.VideoCapture(VIDEO_INPUT_PATH)
    
    if not cap.isOpened():
        if use_camera:
            print(f"Error: Could not open camera with ID: {camera_id}")
        else:
            print(f"Error: Could not open video file: {VIDEO_INPUT_PATH}")
        return
    
    # 初始化MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils
    
    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if use_camera:
        total_frames = float('inf')  # 摄像头模式下无限帧数
    else:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 初始化视频写入器（如果需要保存）
    video_writer = None
    if VIDEO_OUTPUT_PATH:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, FRAME_RATE, (frame_width, frame_height))
    
    current_frame_idx = 0
    
    # 主处理循环
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 转换为RGB (MediaPipe需要RGB格式)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        state = g_interaction_state
        
        # 提取手部关键点
        left_hand_landmarks = None
        right_hand_landmarks = None
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                if hand_label == LEFT_HAND_LABEL:
                    left_hand_landmarks = hand_landmarks
                elif hand_label == RIGHT_HAND_LABEL:
                    right_hand_landmarks = hand_landmarks
        
        # 提取左手点击点
        raw_left_hand_click_point = extract_left_hand_click_point(left_hand_landmarks, frame_width, frame_height)
        
        # 提取右手各手指中轴线
        right_hand_finger_centerlines = extract_finger_centerlines(right_hand_landmarks, frame_width, frame_height)
        
        # 找到距离左手最近的右手手指
        closest_finger_name, raw_closest_finger_centerline_point, min_finger_distance = get_closest_finger_to_left_hand(
            right_hand_finger_centerlines, raw_left_hand_click_point)

        # 更新历史记录
        state["history_left_hand_click_point_raw"].append(raw_left_hand_click_point)
        state["history_target_finger_centerline_point_raw"].append(raw_closest_finger_centerline_point)

        # 平滑处理
        smoothed_left_hand_click_point = smooth_coordinates(state["history_left_hand_click_point_raw"])
        smoothed_target_finger_centerline_point = smooth_coordinates(state["history_target_finger_centerline_point_raw"])

        state["current_left_hand_click_point_display"] = smoothed_left_hand_click_point 
        state["current_target_finger_centerline_point_display"] = smoothed_target_finger_centerline_point 
        state["current_target_finger_name"] = closest_finger_name

        # --- 三阶段点击检测逻辑 ---
        is_in_cooldown = current_frame_idx < state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES
        current_distance = None
        
        if smoothed_left_hand_click_point and smoothed_target_finger_centerline_point:
            current_distance = calculate_point_distance(smoothed_left_hand_click_point, smoothed_target_finger_centerline_point)
            state["history_distance"].append(current_distance)
            
            # 计算当前左手速度
            current_velocity = calculate_velocity(state["history_left_hand_click_point_raw"])
            if current_velocity is not None:
                state["history_left_hand_velocity"].append(current_velocity)
        else:
            # 检查从哪个状态切换到IDLE
            if state["phase"] != "IDLE":
                prev_phase = state["phase"]
                lost_left_hand = smoothed_left_hand_click_point is None
                lost_right_hand = smoothed_target_finger_centerline_point is None
                loss_info = []
                if lost_left_hand: loss_info.append("left_hand")
                if lost_right_hand: loss_info.append("right_hand")
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - lost {', '.join(loss_info)}")
            
            state["phase"] = "IDLE"
            state["last_action_text"] = "Hand Lost"
            current_distance = float('inf')
            state["history_distance"].append(current_distance)

        # 冷却期处理
        if is_in_cooldown:
            state["phase"] = "COOLDOWN"
            cooldown_remaining = (state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES) - current_frame_idx
            state["last_action_text"] = f"Cooldown... ({cooldown_remaining}f)"
            if cooldown_remaining == CLICK_COOLDOWN_FRAMES - 1:
                print(f"Frame {current_frame_idx}: Entering COOLDOWN for {CLICK_COOLDOWN_FRAMES} frames")
            elif cooldown_remaining == 1:
                print(f"Frame {current_frame_idx}: COOLDOWN ending, will return to IDLE next frame")
        elif current_distance == float('inf'):
            if state["phase"] != "IDLE":
                prev_phase = state["phase"]
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - hands lost")
            state["phase"] = "IDLE"
            state["last_action_text"] = "No hands detected"
        else:
            # 冷却期结束
            if state["phase"] == "COOLDOWN":
                print(f"Frame {current_frame_idx}: COOLDOWN -> IDLE - cooldown ended, ready for detection")
                state["phase"] = "IDLE"
                state["last_action_text"] = "Ready for detection"
            
            # 三阶段状态机逻辑
            current_velocity = calculate_velocity(state["history_left_hand_click_point_raw"])
            
            if state["phase"] == "IDLE":
                # 检查是否进入接近阶段
                has_velocity = current_velocity is not None
                recent_click = current_frame_idx < state["last_click_detected_at_frame"] + (CLICK_COOLDOWN_FRAMES // 2)
                
                if has_velocity and not recent_click:
                    # 检查速度方向是否指向目标手指
                    target_direction = calculate_direction_to_target(smoothed_left_hand_click_point, smoothed_target_finger_centerline_point)
                    if target_direction is not None:
                        alignment = calculate_cosine_similarity(current_velocity, target_direction)
                        
                        if alignment > APPROACH_ALIGNMENT_THRESHOLD:
                            state["phase"] = "APPROACH"
                            state["approach_start_frame"] = current_frame_idx
                            state["approach_sustained_frames"] = 1
                            state["approach_direction"] = current_velocity.copy()
                            finger_name_en = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                            state["last_action_text"] = f"Approaching {finger_name_en}..."
                            print(f"Frame {current_frame_idx}: IDLE -> APPROACH (alignment: {alignment:.3f}, distance: {current_distance:.1f}, target: {finger_name_en})")
                        else:
                            state["last_action_text"] = f"Not aligned (sim: {alignment:.2f})"
                            if len(state["history_distance"]) > 5:
                                print(f"Frame {current_frame_idx}: APPROACH rejected - poor alignment {alignment:.3f} < {APPROACH_ALIGNMENT_THRESHOLD}")
                    else:
                        state["last_action_text"] = "No direction"
                        if len(state["history_distance"]) > 5:
                            print(f"Frame {current_frame_idx}: APPROACH rejected - cannot calculate target direction")
                elif recent_click:
                    state["last_action_text"] = "Recent click - avoiding false positive"
                    if state.get("last_recent_click_frame") != current_frame_idx:
                        print(f"Frame {current_frame_idx}: IDLE - avoiding approach detection due to recent click")
                        state["last_recent_click_frame"] = current_frame_idx
                else:
                    state["last_action_text"] = "Idle - no velocity"
                    if len(state["history_distance"]) > 5:
                        print(f"Frame {current_frame_idx}: IDLE - cannot start approach: no velocity data")
                    
            elif state["phase"] == "APPROACH":
                # 接近阶段，检查是否进入接触阶段
                state["approach_sustained_frames"] += 1
                
                if current_distance <= CONTACT_DISTANCE_THRESHOLD:
                    # 进入接触阶段
                    state["phase"] = "CONTACT"
                    state["contact_start_frame"] = current_frame_idx
                    state["contact_sustained_frames"] = 1
                    state["min_distance_in_contact"] = current_distance
                    finger_name_en = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                    state["last_action_text"] = f"Contact with {finger_name_en}!"
                    print(f"Frame {current_frame_idx}: APPROACH -> CONTACT (distance: {current_distance:.1f} <= {CONTACT_DISTANCE_THRESHOLD}, target: {finger_name_en})")
                else:
                    finger_name_en = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                    state["last_action_text"] = f"Approaching {finger_name_en}... ({state['approach_sustained_frames']}f)"
                    
            elif state["phase"] == "CONTACT":
                # 接触阶段，检查是否进入撤离阶段
                state["contact_sustained_frames"] += 1
                state["min_distance_in_contact"] = min(state["min_distance_in_contact"], current_distance)
                
                distance_increasing = is_distance_increasing(state["history_distance"], RETREAT_MIN_FRAMES)
                contact_duration_sufficient = state["contact_sustained_frames"] >= CONTACT_MIN_FRAMES
                
                if distance_increasing and contact_duration_sufficient:
                    # 进入撤离阶段
                    state["phase"] = "RETREAT"
                    state["retreat_start_frame"] = current_frame_idx
                    state["retreat_sustained_frames"] = 1
                    finger_name_en = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                    state["last_action_text"] = f"Retreating from {finger_name_en}..."
                    print(f"Frame {current_frame_idx}: CONTACT -> RETREAT (contact_frames: {state['contact_sustained_frames']}, min_distance: {state['min_distance_in_contact']:.1f}, target: {finger_name_en})")
                    
                elif state["contact_sustained_frames"] > CONTACT_MAX_FRAMES:
                    # 接触时间过长，重置
                    state["phase"] = "IDLE"
                    state["last_action_text"] = "Contact too long"
                    print(f"Frame {current_frame_idx}: CONTACT -> IDLE - contact too long ({state['contact_sustained_frames']} > {CONTACT_MAX_FRAMES} frames)")
                else:
                    reasons = []
                    if not distance_increasing:
                        recent_distances = [d for d in list(state["history_distance"])[-RETREAT_MIN_FRAMES:] if d != float('inf')]
                        if len(recent_distances) >= 2:
                            reasons.append(f"distance not increasing ({recent_distances[-2]:.1f} -> {recent_distances[-1]:.1f})")
                        else:
                            reasons.append("insufficient distance data for retreat check")
                    if not contact_duration_sufficient:
                        reasons.append(f"contact duration insufficient ({state['contact_sustained_frames']} < {CONTACT_MIN_FRAMES})")
                    
                    if len(reasons) > 0 and state["contact_sustained_frames"] % 3 == 0:
                        print(f"Frame {current_frame_idx}: CONTACT - cannot retreat: {', '.join(reasons)}")
                    
                    finger_name_en = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                    state["last_action_text"] = f"In Contact with {finger_name_en} ({state['contact_sustained_frames']}f, min_d:{state['min_distance_in_contact']:.1f})"
                    
            elif state["phase"] == "RETREAT":
                # 撤离阶段，立即判定为完整的点击动作
                state["retreat_sustained_frames"] += 1
                
                # 完整的三阶段点击动作完成！(APPROACH -> CONTACT -> RETREAT)
                finger_name_cn = FINGER_NAMES_EN.get(closest_finger_name, closest_finger_name)
                print(f"Frame {current_frame_idx}: Left hand clicks {finger_name_cn} >>> DETECTED! <<<")
                print(f"  -> Approach: {state['approach_sustained_frames']}f, Contact: {state['contact_sustained_frames']}f, Retreat: {state['retreat_sustained_frames']}f")
                print(f"  -> Min distance: {state['min_distance_in_contact']:.1f}px, Current distance: {current_distance:.1f}px")
                
                # 记录点击并开始冷却期
                state["last_click_detected_at_frame"] = current_frame_idx
                state["phase"] = "IDLE"
                state["last_action_text"] = f"Clicked {finger_name_cn}!"
                click_count += 1
                if closest_finger_name in finger_click_stats:
                    finger_click_stats[closest_finger_name] += 1
                print(f"Frame {current_frame_idx}: RETREAT -> IDLE - click detected, cooldown will start next frame")

        # 可视化处理
        output_frame = frame.copy()
        
        # 绘制手部关键点
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                
                # 绘制手部骨架
                mp_drawing.draw_landmarks(
                    output_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 0, 255) if hand_label == LEFT_HAND_LABEL else (255, 0, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                )
        
        # 绘制右手各手指中轴线点
        for finger_name, centerline_point in right_hand_finger_centerlines.items():
            color = (0, 255, 0) if finger_name == closest_finger_name else (128, 128, 128)
            cv2.circle(output_frame, centerline_point, 5, color, -1)
            cv2.putText(output_frame, FINGER_NAMES_EN[finger_name], 
                       (centerline_point[0] + 8, centerline_point[1] - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        
        # 显示关键点
        vis_left_click_point = state["current_left_hand_click_point_display"]
        vis_target_centerline_point = state["current_target_finger_centerline_point_display"]
        
        if vis_left_click_point:
            cv2.circle(output_frame, vis_left_click_point, 8, (0, 255, 255), -1)  # 黄色 - 左手点击点
            cv2.putText(output_frame, "L", (vis_left_click_point[0] + 10, vis_left_click_point[1] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
        
        if vis_target_centerline_point:
            cv2.circle(output_frame, vis_target_centerline_point, 8, (0, 255, 0), -1)  # 绿色 - 目标手指点
            finger_name_cn = FINGER_NAMES_EN.get(state["current_target_finger_name"], "?")
            cv2.putText(output_frame, finger_name_cn, (vis_target_centerline_point[0] + 10, vis_target_centerline_point[1] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
        
        # 连线和距离显示
        if vis_left_click_point and vis_target_centerline_point:
            cv2.line(output_frame, vis_left_click_point, vis_target_centerline_point, (255, 255, 0), 2)
            dist_text = f"D: {calculate_point_distance(vis_left_click_point, vis_target_centerline_point):.1f}"
            cv2.putText(output_frame, dist_text, (frame_width - 150, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2, cv2.LINE_AA)
        
        # 状态信息
        cv2.putText(output_frame, state["last_action_text"], (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(output_frame, f"Phase: {state['phase']}", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(output_frame, f"Total Clicks: {click_count}", (20, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        
        # 显示各手指点击统计
        y_offset = 130
        for finger_name, count in finger_click_stats.items():
            finger_name_cn = FINGER_NAMES_EN[finger_name]
            cv2.putText(output_frame, f"{finger_name_cn}: {count}", (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y_offset += 25
        
        cv2.putText(output_frame, "Left->Right Finger Click", (20, y_offset + 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # 如果使用摄像头，添加控制提示
        if use_camera:
            cv2.putText(output_frame, "Press 'q' to quit, 'r' to reset", (20, frame_height - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # 保存视频帧（如果启用）
        if video_writer:
            video_writer.write(output_frame)
        
        # 实时显示（摄像头模式）
        if use_camera:
            cv2.imshow('Finger Click Detection', output_frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting...")
                break
            elif key == ord('r'):
                print("Resetting statistics...")
                click_count = 0
                finger_click_stats = {finger: 0 for finger in FINGER_NAMES_EN.keys()}
                # 重置状态机
                g_interaction_state = {
                    "phase": "IDLE",
                    "history_left_hand_click_point_raw": deque(maxlen=HISTORY_LENGTH),
                    "history_target_finger_centerline_point_raw": deque(maxlen=HISTORY_LENGTH),
                    "history_distance": deque(maxlen=HISTORY_LENGTH),
                    "history_left_hand_velocity": deque(maxlen=VELOCITY_CALCULATION_WINDOW),
                    "approach_start_frame": -1,
                    "approach_sustained_frames": 0,
                    "approach_avg_velocity": None,
                    "approach_direction": None,
                    "contact_start_frame": -1,
                    "contact_sustained_frames": 0,
                    "min_distance_in_contact": float('inf'),
                    "retreat_start_frame": -1,
                    "retreat_sustained_frames": 0,
                    "last_click_detected_at_frame": -float('inf'),
                    "current_left_hand_click_point_display": None,
                    "current_target_finger_centerline_point_display": None,
                    "current_target_finger_name": None,
                    "last_action_text": "",
                    "last_recent_click_frame": -1
                }
        
        current_frame_idx += 1
        
        # 显示进度（仅视频模式）
        if not use_camera and current_frame_idx % 30 == 0:
            progress = (current_frame_idx / total_frames) * 100
            print(f"Processing... {progress:.1f}% ({current_frame_idx}/{total_frames})")
    
    # 清理资源
    cap.release()
    if video_writer:
        video_writer.release()
    if use_camera:
        cv2.destroyAllWindows()
    hands.close()
    
    # 输出结果
    if use_camera:
        print(f"Real-time detection ended.")
    else:
        print(f"Video with finger click detection saved to: {VIDEO_OUTPUT_PATH}")
    print(f"Total clicks detected: {click_count}")
    print("Finger click statistics:")
    for finger_name, count in finger_click_stats.items():
        finger_name_en = FINGER_NAMES_EN[finger_name]
        print(f"  {finger_name_en}: {count} clicks")

if __name__ == '__main__':
    main()
