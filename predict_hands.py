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
DEFAULT_MASK_DIR_OBJ1 = '/root/sam2/masks_mediapipe'  # 默认对象1的掩码文件夹路径
DEFAULT_MASK_DIR_OBJ2 = '/root/sam2/masks_mediapipe'  # 默认对象2的掩码文件夹路径
FRAME_RATE = 30  # 输出视频的帧率

# 根据命令行参数设置的全局变量（在main函数中设置）
MASK_DIR_OBJ1 = None
MASK_DIR_OBJ2 = None
VIDEO_OUTPUT_PATH = None

# 手部角色定义 (根据您的 obj_id 和实际左右手对应关系进行配置)
ACTIVE_HAND_OBJ_ID = 2  # 执行点击动作的手的对象ID (例如，用户的左手)
TARGET_HAND_OBJ_ID = 1  # 被点击的目标手对象ID (例如，用户的右手)


# 滑动窗口与历史数据
WINDOW_SIZE = 5  # 用于is_hand_stationary判断的窗口大小 (原IoU逻辑用)
HISTORY_LENGTH = 10  # 用于新状态机存储历史关键点/距离的帧数
SMOOTHING_WINDOW_SIZE = 3 # 用于坐标平滑的窗口大小

# 手部静止判断 (可用于判断目标手是否稳定)
STATIONARY_THRESHOLD_MASK_DIFF = 2.0  # 基于掩码差异的静止阈值
STATIONARY_THRESHOLD_CENTROID_MOVE = 6.0 # 基于质心移动的静止阈值 (像素), 进一步降低以适应快速点击时目标手的微动
TARGET_STATIONARY_HISTORY_WINDOW_DIVISOR = 3 # 用于判断目标手稳定性的历史窗口长度除数 (HISTORY_LENGTH / THIS_VALUE)

# 状态机核心参数 (三阶段点击检测: 接近->接触->撤离)
# 第1阶段：接近 (Approach)
APPROACH_MIN_FRAMES = 2  # 接近阶段至少持续的帧数
APPROACH_ALIGNMENT_THRESHOLD = 0.3  # 速度方向与指向目标方向的余弦相似度阈值 (0.6约等于53度)
APPROACH_DISTANCE_DECREASE_RATIO = 0.95  # 距离减小的比例阈值

# 第2阶段：接触 (Contact/Click)
CONTACT_DISTANCE_THRESHOLD = 200  # 接触距离阈值，比原来更严格
CONTACT_MIN_FRAMES = 1  # 接触状态至少持续的帧数
CONTACT_MAX_FRAMES = 8  # 接触状态最多持续的帧数
SPEED_REDUCTION_THRESHOLD = 0.2  # 速度骤减阈值，当前速度相对于接近阶段平均速度的比例

# 第3阶段：撤离 (Retreat)
RETREAT_MIN_FRAMES = 1  # 撤离阶段至少持续的帧数
RETREAT_DISTANCE_INCREASE_RATIO = 1.05  # 距离增大的比例阈值
RETREAT_DIRECTION_THRESHOLD = -0.1  # 撤离方向与接近方向的余弦相似度阈值 (-0.3约等于107度)
RETREAT_GRACE_FRAMES = 3  # 撤离阶段允许距离继续减小的宽限帧数
RETREAT_MIN_DISTANCE_FOR_CLICK = 100  # 如果距离小于此值，可以仅基于方向判断点击

# 通用参数
CLICK_COOLDOWN_FRAMES = int(FRAME_RATE * 0.50)  # 冷却时间，增加到0.5秒避免重复检测
VELOCITY_CALCULATION_WINDOW = 3  # 计算速度的滑动窗口大小
MERGE_CLICK_FRAME_WINDOW = 10  # 合并点击的帧窗口

# 指尖检测相关参数 (这些也需要仔细调整!)
FINGERTIP_CONTOUR_MIN_AREA = 60   # 手部轮廓的最小像素面积, 稍降低
FINGERTIP_MAX_COUNT = 1           # 主要检测的指尖数量
FINGERTIP_DEFECT_MIN_DEPTH = 30    # 凸缺陷的最小深度 (像素值), 稍降低
FINGERTIP_DEFECT_MAX_ANGLE_DEG = 80 # 形成指尖的凹陷角度上限（度数）, 稍放宽

# --- 全局状态变量 (用于三阶段状态机) ---
g_interaction_state = {
    "phase": "IDLE",  # IDLE, APPROACH, CONTACT, RETREAT, COOLDOWN
    "history_fingertip_active_raw": deque(maxlen=HISTORY_LENGTH),
    "history_target_centroid_raw": deque(maxlen=HISTORY_LENGTH),
    "history_distance": deque(maxlen=HISTORY_LENGTH),
    "history_fingertip_velocity": deque(maxlen=VELOCITY_CALCULATION_WINDOW),
    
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
    "current_fingertip_active_display": None,
    "current_target_centroid_display": None,
    "last_action_text": "",
    "last_recent_click_frame": -1  # 用于跟踪最近一次避免重复检测的帧
}



def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Three-stage click detection with configurable mask directories')
    parser.add_argument('--object', type=str, choices=['hands', 'figure'], 
                       default='hands', help='Object type for detection (hands or figure)')
    return parser.parse_args()

def setup_mask_directories(object_type):
    """根据对象类型设置掩码文件夹路径"""
    base_dir = '/root/sam2'
    
    if object_type == 'hands':
        mask_dir_obj1 = os.path.join(base_dir, 'masks_hands')
        mask_dir_obj2 = os.path.join(base_dir, 'masks_hands')
        video_output_path = os.path.join(base_dir, 'output_video/hands.mp4')
    elif object_type == 'figure':
        mask_dir_obj1 = os.path.join(base_dir, 'masks_hands')
        mask_dir_obj2 = os.path.join(base_dir, 'masks_figure')
        video_output_path = os.path.join(base_dir, 'output_video/figure.mp4')
    else:
        # 默认情况
        mask_dir_obj1 = DEFAULT_MASK_DIR_OBJ1
        mask_dir_obj2 = DEFAULT_MASK_DIR_OBJ2
        video_output_path = os.path.join(base_dir, 'output_video_three_stage_detection.mp4')
    
    return mask_dir_obj1, mask_dir_obj2, video_output_path

def main():
    global g_interaction_state, MASK_DIR_OBJ1, MASK_DIR_OBJ2, VIDEO_OUTPUT_PATH
    
    # 解析命令行参数
    args = parse_arguments()
    
    # 设置掩码文件夹路径和输出视频路径
    MASK_DIR_OBJ1, MASK_DIR_OBJ2, VIDEO_OUTPUT_PATH = setup_mask_directories(args.object)
    
    click_count = 0
    
    # 打印配置信息
    print("=== Three-Stage Click Detection Configuration ===")
    print(f"Object Type: {args.object}")
    print(f"Object 1 Mask Directory: {MASK_DIR_OBJ1}")
    print(f"Object 2 Mask Directory: {MASK_DIR_OBJ2}")
    print(f"Output Video Path: {VIDEO_OUTPUT_PATH}")
    print(f"Active Hand ID: {ACTIVE_HAND_OBJ_ID}, Target Hand ID: {TARGET_HAND_OBJ_ID}")
    print(f"Stage 1 - Approach: only direction check, alignment_threshold={APPROACH_ALIGNMENT_THRESHOLD}")
    print(f"Stage 2 - Contact: distance_threshold={CONTACT_DISTANCE_THRESHOLD}, min_frames={CONTACT_MIN_FRAMES}, max_frames={CONTACT_MAX_FRAMES}")
    print(f"Stage 3 - Retreat: immediate click detection upon entering retreat stage")
    print(f"Cooldown: {CLICK_COOLDOWN_FRAMES} frames ({CLICK_COOLDOWN_FRAMES/FRAME_RATE:.2f}s) - prevents duplicate detection")
    print("=" * 50)
    
    os.makedirs(os.path.dirname(VIDEO_OUTPUT_PATH), exist_ok=True)
    
    # 检查两个掩码文件夹是否存在
    if not os.path.isdir(MASK_DIR_OBJ1):
        print(f"Error: Object 1 mask directory '{MASK_DIR_OBJ1}' not found.")
        return
    if not os.path.isdir(MASK_DIR_OBJ2):
        print(f"Error: Object 2 mask directory '{MASK_DIR_OBJ2}' not found.")
        return
    
    # 收集两个文件夹中的掩码文件
    obj1_mask_files = [f for f in os.listdir(MASK_DIR_OBJ1) if f.endswith('.png')]
    obj2_mask_files = [f for f in os.listdir(MASK_DIR_OBJ2) if f.endswith('.png')]
    
    if not obj1_mask_files and not obj2_mask_files:
        print(f"Error: No PNG mask files found in either directory.")
        return
    
    # 获取图像尺寸（从任一可用的掩码文件）
    sample_file = None
    sample_dir = None
    if obj1_mask_files:
        sample_file = obj1_mask_files[0]
        sample_dir = MASK_DIR_OBJ1
    elif obj2_mask_files:
        sample_file = obj2_mask_files[0]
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
    
    # 处理对象1的掩码文件
    for fn in obj1_mask_files:
        try:
            parts = fn.split('_')
            frame_idx, obj_id = int(parts[1]), int(parts[3].split('.')[0])
            if frame_idx not in frames_data:
                frames_data[frame_idx] = {}
            frames_data[frame_idx][obj_id] = os.path.join(MASK_DIR_OBJ1, fn)
        except:
            print(f"Warning: Could not parse filename '{fn}' from obj1 directory. Skipping.")
    
    # 处理对象2的掩码文件
    for fn in obj2_mask_files:
        try:
            parts = fn.split('_')
            frame_idx, obj_id = int(parts[1]), int(parts[3].split('.')[0])
            if frame_idx not in frames_data:
                frames_data[frame_idx] = {}
            frames_data[frame_idx][obj_id] = os.path.join(MASK_DIR_OBJ2, fn)
        except:
            print(f"Warning: Could not parse filename '{fn}' from obj2 directory. Skipping.")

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

        # --- 三阶段点击检测逻辑 (接近->接触->撤离) ---
        is_in_cooldown = current_frame_idx < state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES
        current_distance = None
        
        if smoothed_selected_fingertip and smoothed_target_centroid:
            current_distance = calculate_point_distance(smoothed_selected_fingertip, smoothed_target_centroid)
            state["history_distance"].append(current_distance)
            
            # 计算当前指尖速度
            current_velocity = calculate_velocity(state["history_fingertip_active_raw"])
            if current_velocity is not None:
                state["history_fingertip_velocity"].append(current_velocity)
        else:
            # 检查是从哪个状态切换到IDLE的
            if state["phase"] != "IDLE":
                prev_phase = state["phase"]
                lost_fingertip = smoothed_selected_fingertip is None
                lost_centroid = smoothed_target_centroid is None
                loss_info = []
                if lost_fingertip: loss_info.append("fingertip")
                if lost_centroid: loss_info.append("centroid")
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - lost {', '.join(loss_info)}")
            
            state["phase"] = "IDLE"
            state["last_action_text"] = "Keypoints Lost"
            current_distance = float('inf')
            state["history_distance"].append(current_distance)

        # 如果在冷却期，直接跳过检测
        if is_in_cooldown:
            state["phase"] = "COOLDOWN"
            cooldown_remaining = (state["last_click_detected_at_frame"] + CLICK_COOLDOWN_FRAMES) - current_frame_idx
            state["last_action_text"] = f"Cooldown... ({cooldown_remaining}f)"
            # 只在进入冷却期的第一帧打印
            if cooldown_remaining == CLICK_COOLDOWN_FRAMES - 1:
                print(f"Frame {current_frame_idx}: Entering COOLDOWN for {CLICK_COOLDOWN_FRAMES} frames")
            # 只在冷却期的最后一帧打印
            elif cooldown_remaining == 1:
                print(f"Frame {current_frame_idx}: COOLDOWN ending, will return to IDLE next frame")
        elif current_distance == float('inf'):
            # 检查是从哪个状态切换到IDLE的
            if state["phase"] != "IDLE":
                prev_phase = state["phase"]
                print(f"Frame {current_frame_idx}: {prev_phase} -> IDLE - keypoints lost")
            state["phase"] = "IDLE"
            state["last_action_text"] = "No keypoints"
        else:
            # 如果之前在COOLDOWN状态，现在冷却期结束了
            if state["phase"] == "COOLDOWN":
                print(f"Frame {current_frame_idx}: COOLDOWN -> IDLE - cooldown ended, ready for detection")
                state["phase"] = "IDLE"
                state["last_action_text"] = "Ready for detection"
            
            # 三阶段状态机逻辑
            current_velocity = calculate_velocity(state["history_fingertip_active_raw"])
            
            if state["phase"] == "IDLE":
                # 检查是否进入接近阶段（只判断运动方向，不判断距离）
                has_velocity = current_velocity is not None
                
                # 额外检查：如果刚刚检测到点击，避免将反向运动误判为新的接近
                recent_click = current_frame_idx < state["last_click_detected_at_frame"] + (CLICK_COOLDOWN_FRAMES // 2)
                
                if has_velocity and not recent_click:
                    # 检查速度方向是否指向目标
                    target_direction = calculate_direction_to_target(smoothed_selected_fingertip, smoothed_target_centroid)
                    if target_direction is not None:
                        alignment = calculate_cosine_similarity(current_velocity, target_direction)
                        
                        if alignment > APPROACH_ALIGNMENT_THRESHOLD:
                            state["phase"] = "APPROACH"
                            state["approach_start_frame"] = current_frame_idx
                            state["approach_sustained_frames"] = 1
                            state["approach_direction"] = current_velocity.copy()
                            state["last_action_text"] = "Approaching..."
                            print(f"Frame {current_frame_idx}: IDLE -> APPROACH (alignment: {alignment:.3f}, distance: {current_distance:.1f})")
                        else:
                            state["last_action_text"] = f"Not aligned (sim: {alignment:.2f})"
                            if len(state["history_distance"]) > 5:  # 只在有足够历史数据时打印
                                print(f"Frame {current_frame_idx}: APPROACH rejected - poor alignment {alignment:.3f} < {APPROACH_ALIGNMENT_THRESHOLD}")
                    else:
                        state["last_action_text"] = "No direction"
                        if len(state["history_distance"]) > 5:  # 只在有足够历史数据时打印
                            print(f"Frame {current_frame_idx}: APPROACH rejected - cannot calculate target direction")
                elif recent_click:
                    state["last_action_text"] = "Recent click - avoiding false positive"
                    # 只在刚进入这个状态时打印一次
                    if state.get("last_recent_click_frame") != current_frame_idx:
                        print(f"Frame {current_frame_idx}: IDLE - avoiding approach detection due to recent click")
                        state["last_recent_click_frame"] = current_frame_idx
                else:
                    state["last_action_text"] = "Idle - no velocity"
                    if len(state["history_distance"]) > 5:  # 只在有足够历史数据时打印
                        print(f"Frame {current_frame_idx}: IDLE - cannot start approach: no velocity data")
                    
            elif state["phase"] == "APPROACH":
                # 在接近阶段，检查是否进入接触阶段
                state["approach_sustained_frames"] += 1
                
                if current_distance <= CONTACT_DISTANCE_THRESHOLD:
                    # 进入接触阶段
                    state["phase"] = "CONTACT"
                    state["contact_start_frame"] = current_frame_idx
                    state["contact_sustained_frames"] = 1
                    state["min_distance_in_contact"] = current_distance
                    state["last_action_text"] = "Contact!"
                    print(f"Frame {current_frame_idx}: APPROACH -> CONTACT (distance: {current_distance:.1f} <= {CONTACT_DISTANCE_THRESHOLD})")
                else:
                    # 继续接近，不再检查距离是否减小
                    state["last_action_text"] = f"Approaching... ({state['approach_sustained_frames']}f)"
                    
            elif state["phase"] == "CONTACT":
                # 在接触阶段，检查是否进入撤离阶段
                state["contact_sustained_frames"] += 1
                state["min_distance_in_contact"] = min(state["min_distance_in_contact"], current_distance)
                
                # 检查速度是否骤减（点击特征）
                current_velocity_mag = calculate_velocity_magnitude(current_velocity)
                distance_increasing = is_distance_increasing(state["history_distance"], RETREAT_MIN_FRAMES)
                contact_duration_sufficient = state["contact_sustained_frames"] >= CONTACT_MIN_FRAMES
                
                if distance_increasing and contact_duration_sufficient:
                    # 进入撤离阶段
                    state["phase"] = "RETREAT"
                    state["retreat_start_frame"] = current_frame_idx
                    state["retreat_sustained_frames"] = 1
                    state["last_action_text"] = "Retreating..."
                    print(f"Frame {current_frame_idx}: CONTACT -> RETREAT (contact_frames: {state['contact_sustained_frames']}, min_distance: {state['min_distance_in_contact']:.1f})")
                    
                elif state["contact_sustained_frames"] > CONTACT_MAX_FRAMES:
                    # 接触时间过长，重置
                    state["phase"] = "IDLE"
                    state["last_action_text"] = "Contact too long"
                    print(f"Frame {current_frame_idx}: CONTACT -> IDLE - contact too long ({state['contact_sustained_frames']} > {CONTACT_MAX_FRAMES} frames)")
                else:
                    # 详细说明为什么没有进入撤离阶段
                    reasons = []
                    if not distance_increasing:
                        recent_distances = [d for d in list(state["history_distance"])[-RETREAT_MIN_FRAMES:] if d != float('inf')]
                        if len(recent_distances) >= 2:
                            reasons.append(f"distance not increasing ({recent_distances[-2]:.1f} -> {recent_distances[-1]:.1f})")
                        else:
                            reasons.append("insufficient distance data for retreat check")
                    if not contact_duration_sufficient:
                        reasons.append(f"contact duration insufficient ({state['contact_sustained_frames']} < {CONTACT_MIN_FRAMES})")
                    
                    if len(reasons) > 0 and state["contact_sustained_frames"] % 3 == 0:  # 每3帧打印一次避免刷屏
                        print(f"Frame {current_frame_idx}: CONTACT - cannot retreat: {', '.join(reasons)}")
                    
                    state["last_action_text"] = f"In Contact ({state['contact_sustained_frames']}f, min_d:{state['min_distance_in_contact']:.1f})"
                    
            elif state["phase"] == "RETREAT":
                # 在撤离阶段，立即判定为完整的点击动作
                state["retreat_sustained_frames"] += 1
                
                # 完整的三阶段点击动作完成！(APPROACH -> CONTACT -> RETREAT)
                action_hand_name_en = "Left Hand" if ACTIVE_HAND_OBJ_ID == 1 else "Right Hand"
                target_hand_name_en = "Right Hand" if TARGET_HAND_OBJ_ID == 2 else "Left Hand"
                if ACTIVE_HAND_OBJ_ID == TARGET_HAND_OBJ_ID:
                    target_hand_name_en = "Same Hand"
                
                print(f"Frame {current_frame_idx}: {action_hand_name_en}(ID:{ACTIVE_HAND_OBJ_ID}) clicks {target_hand_name_en}(ID:{TARGET_HAND_OBJ_ID}) >>> DETECTED (three-stage)! <<<")
                print(f"  -> Approach: {state['approach_sustained_frames']}f, Contact: {state['contact_sustained_frames']}f, Retreat: {state['retreat_sustained_frames']}f")
                print(f"  -> Min distance: {state['min_distance_in_contact']:.1f}px, Current distance: {current_distance:.1f}px")
                
                # 记录点击并开始冷却期，直接回到IDLE状态以准备下一次检测
                state["last_click_detected_at_frame"] = current_frame_idx
                state["phase"] = "IDLE"  # 直接回到IDLE，冷却期会在下一帧开始
                state["last_action_text"] = "Click Detected!"
                click_count += 1
                print(f"Frame {current_frame_idx}: RETREAT -> IDLE - click detected, cooldown will start next frame")

        # CLICKED状态自动转换为COOLDOWN（点击检测完成后的处理）
        # 注意：CLICKED状态是在RETREAT阶段完成时设置的，这里不需要额外的elif处理
        # 因为CLICKED状态的设置和冷却检查都在上面的逻辑中已经处理了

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
    print(f"Video with three-stage click detection (Approach->Contact->Retreat) saved to: {VIDEO_OUTPUT_PATH}")
    print(f"Total clicks detected: {click_count}")

if __name__ == '__main__':
    main()
