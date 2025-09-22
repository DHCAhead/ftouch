import cv2
import os
import argparse
from PIL import Image
import numpy as np
from collections import deque
from utils import (
    smooth_coordinates, is_target_stationary_by_centroid, calculate_point_distance,
    calculate_velocity, calculate_velocity_magnitude, calculate_cosine_similarity,
    calculate_direction_to_target, is_distance_decreasing, is_distance_increasing,
    safe_calculate_centroid, angle_between_points, find_fingertips_from_mask
)

# --- 默认常量定义 ---
DEFAULT_MASK_DIR_OBJ1 = '/root/sam2/masks_arm/arm'  # arm掩码文件夹路径
DEFAULT_MASK_DIR_OBJ2 = '/root/sam2/masks_arm/left_hand'  # 手部掩码文件夹路径
FRAME_RATE = 30  # 输出视频的帧率

# 根据命令行参数设置的全局变量（在main函数中设置）
MASK_DIR_OBJ1 = None
MASK_DIR_OBJ2 = None
VIDEO_OUTPUT_PATH = None

# 手部角色定义 (arm场景下的对象ID定义)
ARM_OBJ_ID = 1  # 手臂的对象ID
HAND_OBJ_ID = 2  # 手部的对象ID

# 滑动窗口与历史数据
WINDOW_SIZE = 5  # 用于判断的窗口大小
HISTORY_LENGTH = 10  # 用于状态机存储历史关键点/距离的帧数
SMOOTHING_WINDOW_SIZE = 3 # 用于坐标平滑的窗口大小

# 中轴线相关参数
CENTERLINE_SMOOTH_KERNEL_SIZE = 3  # 中轴线平滑的核大小
CENTERLINE_MIN_LENGTH = 20  # 中轴线最小长度（像素）
CENTERLINE_SAMPLE_POINTS = 10  # 从中轴线采样的关键点数量

# 手部静止判断
STATIONARY_THRESHOLD_CENTROID_MOVE = 8.0 # 基于质心移动的静止阈值 (像素)
TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR = 3 # 用于判断目标手稳定性的历史窗口长度除数

# 状态机核心参数 (三阶段点击检测: 接近->接触->撤离)
# 第1阶段：接近 (Approach)
APPROACH_MIN_FRAMES = 2  # 接近阶段至少持续的帧数
APPROACH_ALIGNMENT_THRESHOLD = 0.4  # 速度方向与指向目标方向的余弦相似度阈值
APPROACH_DISTANCE_DECREASE_RATIO = 0.95  # 距离减小的比例阈值

# 第2阶段：接触 (Contact/Click)
CONTACT_DISTANCE_THRESHOLD = 150  # 接触距离阈值，针对arm调整
CONTACT_MIN_FRAMES = 1  # 接触状态至少持续的帧数
CONTACT_MAX_FRAMES = 8  # 接触状态最多持续的帧数
SPEED_REDUCTION_THRESHOLD = 0.2  # 速度骤减阈值

# 第3阶段：撤离 (Retreat)
RETREAT_MIN_FRAMES = 1  # 撤离阶段至少持续的帧数
RETREAT_DISTANCE_INCREASE_RATIO = 1.05  # 距离增大的比例阈值
RETREAT_DIRECTION_THRESHOLD = -0.1  # 撤离方向与接近方向的余弦相似度阈值
RETREAT_GRACE_FRAMES = 3  # 撤离阶段允许距离继续减小的宽限帧数
RETREAT_MIN_DISTANCE_FOR_CLICK = 80  # 如果距离小于此值，可以仅基于方向判断点击

# 通用参数
CLICK_COOLDOWN_FRAMES = int(FRAME_RATE * 0.01)  # 冷却时间，0.5秒避免重复检测
VELOCITY_CALCULATION_WINDOW = 3  # 计算速度的滑动窗口大小
MERGE_CLICK_FRAME_WINDOW = 10  # 合并点击的帧窗口

# 指尖检测相关参数
FINGERTIP_CONTOUR_MIN_AREA = 60   # 手部轮廓的最小像素面积
FINGERTIP_MAX_COUNT = 1           # 主要检测的指尖数量
FINGERTIP_DEFECT_MIN_DEPTH = 30    # 凸缺陷的最小深度 (像素值)
FINGERTIP_DEFECT_MAX_ANGLE_DEG = 80 # 形成指尖的凹陷角度上限（度数）

# --- 全局状态变量 (用于三阶段状态机) ---
g_interaction_state = {
    "phase": "IDLE",  # IDLE, APPROACH, CONTACT, RETREAT, COOLDOWN
    "history_hand_fingertip_raw": deque(maxlen=HISTORY_LENGTH),
    "history_arm_centerline_point_raw": deque(maxlen=HISTORY_LENGTH),
    "history_distance": deque(maxlen=HISTORY_LENGTH),
    "history_hand_velocity": deque(maxlen=VELOCITY_CALCULATION_WINDOW),
    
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
    "current_hand_fingertip_display": None,
    "current_arm_centerline_point_display": None,
    "last_action_text": "",
    "last_recent_click_frame": -1
}

def extract_arm_centerline(arm_mask):
    """
    从arm掩码中提取中轴线 - 椭圆拟合方法（快速）
    使用轮廓椭圆拟合来估算中轴线，比骨架化快很多
    """
    if arm_mask is None or not np.any(arm_mask):
        return []
    
    # 确保掩码是二值的
    if arm_mask.dtype != np.uint8:
        arm_mask = arm_mask.astype(np.uint8)
    
    # 二值化处理
    _, binary_mask = cv2.threshold(arm_mask, 127, 255, cv2.THRESH_BINARY)
    
    # 轻量级形态学处理
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    
    try:
        # 基于轮廓的快速中轴线近似
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return []
        
        # 选择最大的轮廓
        main_contour = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(main_contour) < 100:  # 太小的区域跳过
            return []
        
        # 使用轮廓的椭圆拟合来估算中轴线
        if len(main_contour) >= 5:  # 椭圆拟合至少需要5个点
            ellipse = cv2.fitEllipse(main_contour)
            center, (width, height), angle = ellipse
            
            # 沿椭圆长轴生成中轴线点
            angle_rad = np.radians(angle)
            
            # 确定长轴方向
            if width > height:
                # 宽度更大，沿水平方向
                length = width / 2
                direction = np.array([np.cos(angle_rad), np.sin(angle_rad)])
            else:
                # 高度更大，沿垂直方向  
                length = height / 2
                direction = np.array([-np.sin(angle_rad), np.cos(angle_rad)])
            
            # 在椭圆长轴上采样点作为中轴线
            centerline_points = []
            num_points = min(CENTERLINE_SAMPLE_POINTS, int(length / 10))  # 根据长度调整采样点数
            num_points = max(3, num_points)  # 至少3个点
            
            for i in range(num_points):
                t = (i / max(1, num_points - 1) - 0.5) * 2  # 从-1到1
                point = center + t * length * 0.8 * direction  # 0.8系数避免超出边界
                point = (int(point[0]), int(point[1]))
                
                # 检查点是否在mask内
                if (0 <= point[0] < binary_mask.shape[1] and 
                    0 <= point[1] < binary_mask.shape[0] and
                    binary_mask[point[1], point[0]] > 0):
                    centerline_points.append(point)
            
            return centerline_points
        
        # 备用方法：如果椭圆拟合失败，使用轮廓点的简单采样
        contour_points = [tuple(point[0]) for point in main_contour]
        if len(contour_points) >= CENTERLINE_SAMPLE_POINTS:
            # 均匀采样轮廓点
            step = len(contour_points) // CENTERLINE_SAMPLE_POINTS
            sampled_points = [contour_points[i * step] for i in range(CENTERLINE_SAMPLE_POINTS)]
            return sampled_points
        
        return contour_points
        
    except Exception as e:
        print(f"Warning: Failed to extract centerline: {e}")
        # 最后的备用方案：返回质心
        centroid = safe_calculate_centroid(arm_mask)
        return [centroid] if centroid else []

def get_closest_centerline_point_to_hand(centerline_points, hand_fingertip):
    """
    从arm中轴线关键点中找到距离hand指尖最近的点
    """
    if not centerline_points or hand_fingertip is None:
        return None
    
    min_distance = float('inf')
    closest_point = None
    
    for point in centerline_points:
        distance = calculate_point_distance(point, hand_fingertip)
        if distance < min_distance:
            min_distance = distance
            closest_point = point
    
    return closest_point



def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Arm centerline-based click detection')
    parser.add_argument('--mask_dir_arm', type=str, default=DEFAULT_MASK_DIR_OBJ1,
                       help='Directory containing arm mask files')
    parser.add_argument('--mask_dir_hand', type=str, default=DEFAULT_MASK_DIR_OBJ2,
                       help='Directory containing hand mask files')
    parser.add_argument('--output', type=str, default='/root/sam2/output_video/arm_centerline.mp4',
                       help='Output video path')
    return parser.parse_args()

def main():
    global g_interaction_state, MASK_DIR_OBJ1, MASK_DIR_OBJ2, VIDEO_OUTPUT_PATH
    
    # 解析命令行参数
    args = parse_arguments()
    
    # 设置路径
    MASK_DIR_OBJ1 = args.mask_dir_arm  # arm掩码目录
    MASK_DIR_OBJ2 = args.mask_dir_hand  # hand掩码目录
    VIDEO_OUTPUT_PATH = args.output
    
    click_count = 0
    
    # 打印配置信息
    print("=== Arm Centerline-based Click Detection Configuration ===")
    print(f"Arm Mask Directory: {MASK_DIR_OBJ1}")
    print(f"Hand Mask Directory: {MASK_DIR_OBJ2}")
    print(f"Output Video Path: {VIDEO_OUTPUT_PATH}")
    print(f"Arm ID: {ARM_OBJ_ID}, Hand ID: {HAND_OBJ_ID}")
    print(f"Using fast ellipse fitting method for centerline extraction")
    print(f"Stage 1 - Approach: alignment_threshold={APPROACH_ALIGNMENT_THRESHOLD}")
    print(f"Stage 2 - Contact: distance_threshold={CONTACT_DISTANCE_THRESHOLD}, min_frames={CONTACT_MIN_FRAMES}, max_frames={CONTACT_MAX_FRAMES}")
    print(f"Stage 3 - Retreat: immediate click detection upon entering retreat stage")
    print(f"Cooldown: {CLICK_COOLDOWN_FRAMES} frames ({CLICK_COOLDOWN_FRAMES/FRAME_RATE:.2f}s)")
    print("=" * 60)
    
    os.makedirs(os.path.dirname(VIDEO_OUTPUT_PATH), exist_ok=True)
    
    # 检查掩码文件夹是否存在
    if not os.path.isdir(MASK_DIR_OBJ1):
        print(f"Error: Arm mask directory '{MASK_DIR_OBJ1}' not found.")
        return
    if not os.path.isdir(MASK_DIR_OBJ2):
        print(f"Error: Hand mask directory '{MASK_DIR_OBJ2}' not found.")
        return
    
    # 收集掩码文件
    arm_mask_files = [f for f in os.listdir(MASK_DIR_OBJ1) if f.endswith('.png')]
    hand_mask_files = [f for f in os.listdir(MASK_DIR_OBJ2) if f.endswith('.png')]
    
    if not arm_mask_files and not hand_mask_files:
        print(f"Error: No PNG mask files found in either directory.")
        return
    
    # 获取图像尺寸
    sample_file = None
    sample_dir = None
    if arm_mask_files:
        sample_file = arm_mask_files[0]
        sample_dir = MASK_DIR_OBJ1
    elif hand_mask_files:
        sample_file = hand_mask_files[0]
        sample_dir = MASK_DIR_OBJ2
    
    try:
        with Image.open(os.path.join(sample_dir, sample_file)) as img:
            frame_width, frame_height = img.size
    except Exception as e:
        print(f"Error: Could not read sample mask file: {e}")
        return
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, FRAME_RATE, (frame_width, frame_height))
    frames_data = {}
    
    # 处理arm掩码文件
    for fn in arm_mask_files:
        try:
            parts = fn.split('_')
            frame_idx, obj_id = int(parts[1]), int(parts[3].split('.')[0])
            if frame_idx not in frames_data:
                frames_data[frame_idx] = {}
            frames_data[frame_idx][obj_id] = os.path.join(MASK_DIR_OBJ1, fn)
        except:
            print(f"Warning: Could not parse arm filename '{fn}'. Skipping.")
    
    # 处理hand掩码文件
    for fn in hand_mask_files:
        try:
            parts = fn.split('_')
            frame_idx, obj_id = int(parts[1]), int(parts[3].split('.')[0])
            if frame_idx not in frames_data:
                frames_data[frame_idx] = {}
            frames_data[frame_idx][obj_id] = os.path.join(MASK_DIR_OBJ2, fn)
        except:
            print(f"Warning: Could not parse hand filename '{fn}'. Skipping.")

    # 主处理循环
    for current_frame_idx in sorted(frames_data.keys()):
        frame_paths = frames_data[current_frame_idx]
        arm_mask_arr, hand_mask_arr = None, None
        
        # 加载arm掩码
        if ARM_OBJ_ID in frame_paths:
            try:
                with Image.open(frame_paths[ARM_OBJ_ID]) as img: 
                    arm_mask_arr = np.array(img)
            except: 
                print(f"Warning: Frame {current_frame_idx} Arm (ID: {ARM_OBJ_ID}) mask load failed.")
        
        # 加载hand掩码
        if HAND_OBJ_ID in frame_paths:
            try:
                with Image.open(frame_paths[HAND_OBJ_ID]) as img: 
                    hand_mask_arr = np.array(img)
            except: 
                print(f"Warning: Frame {current_frame_idx} Hand (ID: {HAND_OBJ_ID}) mask load failed.")

        state = g_interaction_state
        
        # 提取手部指尖
        raw_hand_fingertips = find_fingertips_from_mask(hand_mask_arr)
        raw_selected_fingertip = raw_hand_fingertips[0] if raw_hand_fingertips else None
        
        # 提取arm中轴线 - 使用椭圆拟合方法
        arm_centerline_points = extract_arm_centerline(arm_mask_arr)
        
        # 从arm中轴线中找到距离hand最近的点
        raw_arm_centerline_point = get_closest_centerline_point_to_hand(arm_centerline_points, raw_selected_fingertip)

        # 更新历史记录
        state["history_hand_fingertip_raw"].append(raw_selected_fingertip)
        state["history_arm_centerline_point_raw"].append(raw_arm_centerline_point)

        # 平滑处理
        smoothed_hand_fingertip = smooth_coordinates(state["history_hand_fingertip_raw"])
        smoothed_arm_centerline_point = smooth_coordinates(state["history_arm_centerline_point_raw"])

        state["current_hand_fingertip_display"] = smoothed_hand_fingertip 
        state["current_arm_centerline_point_display"] = smoothed_arm_centerline_point 

        # --- 三阶段点击检测逻辑 (使用中轴线点而不是质心) ---
        is_in_cooldown = current_frame_idx < state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES
        current_distance = None
        
        if smoothed_hand_fingertip and smoothed_arm_centerline_point:
            current_distance = calculate_point_distance(smoothed_hand_fingertip, smoothed_arm_centerline_point)
            state["history_distance"].append(current_distance)
            
            # 计算当前手部速度
            current_velocity = calculate_velocity(state["history_hand_fingertip_raw"])
            if current_velocity is not None:
                state["history_hand_velocity"].append(current_velocity)
        else:
            # 检查从哪个状态切换到IDLE
            if state["phase"] != "IDLE":
                prev_phase = state["phase"]
                lost_fingertip = smoothed_hand_fingertip is None
                lost_centerline = smoothed_arm_centerline_point is None
                loss_info = []
                if lost_fingertip: loss_info.append("fingertip")
                if lost_centerline: loss_info.append("centerline")
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - lost {', '.join(loss_info)}")
            
            state["phase"] = "IDLE"
            state["last_action_text"] = "Keypoints Lost"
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
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - keypoints lost")
            state["phase"] = "IDLE"
            state["last_action_text"] = "No keypoints"
        else:
            # 冷却期结束
            if state["phase"] == "COOLDOWN":
                print(f"Frame {current_frame_idx}: COOLDOWN -> IDLE - cooldown ended, ready for detection")
                state["phase"] = "IDLE"
                state["last_action_text"] = "Ready for detection"
            
            # 三阶段状态机逻辑
            current_velocity = calculate_velocity(state["history_hand_fingertip_raw"])
            
            if state["phase"] == "IDLE":
                # 检查是否进入接近阶段
                has_velocity = current_velocity is not None
                recent_click = current_frame_idx < state["last_click_detected_at_frame"] + (CLICK_COOLDOWN_FRAMES // 2)
                
                if has_velocity and not recent_click:
                    # 检查速度方向是否指向arm中轴线点
                    target_direction = calculate_direction_to_target(smoothed_hand_fingertip, smoothed_arm_centerline_point)
                    if target_direction is not None:
                        alignment = calculate_cosine_similarity(current_velocity, target_direction)
                        
                        if alignment > APPROACH_ALIGNMENT_THRESHOLD:
                            state["phase"] = "APPROACH"
                            state["approach_start_frame"] = current_frame_idx
                            state["approach_sustained_frames"] = 1
                            state["approach_direction"] = current_velocity.copy()
                            state["last_action_text"] = "Approaching arm..."
                            print(f"Frame {current_frame_idx}: IDLE -> APPROACH (alignment: {alignment:.3f}, distance: {current_distance:.1f})")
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
                    state["last_action_text"] = "Contact with arm!"
                    print(f"Frame {current_frame_idx}: APPROACH -> CONTACT (distance: {current_distance:.1f} <= {CONTACT_DISTANCE_THRESHOLD})")
                else:
                    state["last_action_text"] = f"Approaching arm... ({state['approach_sustained_frames']}f)"
                    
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
                    state["last_action_text"] = "Retreating from arm..."
                    print(f"Frame {current_frame_idx}: CONTACT -> RETREAT (contact_frames: {state['contact_sustained_frames']}, min_distance: {state['min_distance_in_contact']:.1f})")
                    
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
                    
                    state["last_action_text"] = f"In Contact with arm ({state['contact_sustained_frames']}f, min_d:{state['min_distance_in_contact']:.1f})"
                    
            elif state["phase"] == "RETREAT":
                # 撤离阶段，立即判定为完整的点击动作
                state["retreat_sustained_frames"] += 1
                
                # 完整的三阶段点击动作完成！(APPROACH -> CONTACT -> RETREAT)
                print(f"Frame {current_frame_idx}: Hand touches Arm centerline >>> DETECTED (three-stage)! <<<")
                print(f"  -> Approach: {state['approach_sustained_frames']}f, Contact: {state['contact_sustained_frames']}f, Retreat: {state['retreat_sustained_frames']}f")
                print(f"  -> Min distance: {state['min_distance_in_contact']:.1f}px, Current distance: {current_distance:.1f}px")
                
                # 记录点击并开始冷却期
                state["last_click_detected_at_frame"] = current_frame_idx
                state["phase"] = "IDLE"
                state["last_action_text"] = "Click Detected!"
                click_count += 1
                print(f"Frame {current_frame_idx}: RETREAT -> IDLE - click detected, cooldown will start next frame")

        # 可视化处理
        display_frame_gray = np.zeros((frame_height, frame_width), dtype=np.uint8)
        if arm_mask_arr is not None: 
            display_frame_gray = np.maximum(display_frame_gray, arm_mask_arr)
        if hand_mask_arr is not None: 
            display_frame_gray = np.maximum(display_frame_gray, hand_mask_arr) 
        output_bgr = cv2.cvtColor(display_frame_gray, cv2.COLOR_GRAY2BGR)
        
        # 用不同颜色显示arm和hand
        if arm_mask_arr is not None: 
            output_bgr[arm_mask_arr > 0] = [255, 100, 100]  # 蓝色 - arm (目标手掩码)
        if hand_mask_arr is not None: 
            output_bgr[hand_mask_arr > 0] = [100, 100, 255]  # 红色 - hand (活动手掩码)
        
        # 显示中轴线关键点
        if arm_centerline_points:
            for point in arm_centerline_points:
                cv2.circle(output_bgr, point, 2, (0, 255, 255), -1)  # 黄色小点表示中轴线
        
        # 显示关键点
        vis_fingertip = state["current_hand_fingertip_display"]
        vis_centerline_point = state["current_arm_centerline_point_display"]
        
        if vis_fingertip:
            cv2.circle(output_bgr, vis_fingertip, 7, (0, 255, 255), -1)  # 黄色 - hand fingertip
            cv2.putText(output_bgr, "H", (vis_fingertip[0] + 8, vis_fingertip[1] - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        if vis_centerline_point:
            cv2.circle(output_bgr, vis_centerline_point, 7, (0, 255, 0), -1)  # 绿色 - arm centerline point
            cv2.putText(output_bgr, "A", (vis_centerline_point[0] + 8, vis_centerline_point[1] - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        
        # 连线和距离显示
        if vis_fingertip and vis_centerline_point:
            cv2.line(output_bgr, vis_fingertip, vis_centerline_point, (255, 255, 0), 1)
            dist_text = f"D: {calculate_point_distance(vis_fingertip, vis_centerline_point):.1f}"
            cv2.putText(output_bgr, dist_text, (frame_width - 150, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
        
        # 状态信息
        cv2.putText(output_bgr, state["last_action_text"], (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(output_bgr, f"Phase: {state['phase']}", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(output_bgr, f"Total Clicks: {click_count}", (20, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(output_bgr, "Hand->Arm Centerline", (20, 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        video_writer.write(output_bgr)
    
    video_writer.release()
    print(f"Video with arm centerline-based click detection saved to: {VIDEO_OUTPUT_PATH}")
    print(f"Total clicks detected: {click_count}")

if __name__ == '__main__':
    main()
