#!/usr/bin/env python3
"""
通用工具函数模块
包含手部检测、图像处理等共用功能
"""

import os
import numpy as np
import cv2
import re
import mediapipe as mp
from PIL import Image


def extract_hand_bbox(hand_landmarks, width, height, padding=20):
    """
    从手部关键点提取边界框
    Args:
        hand_landmarks: MediaPipe手部关键点
        width: 图像宽度
        height: 图像高度
        padding: 边界框扩展像素数
    Returns:
        bbox: [x1, y1, x2, y2] 格式的边界框
    """
    x_coords = [landmark.x * width for landmark in hand_landmarks.landmark]
    y_coords = [landmark.y * height for landmark in hand_landmarks.landmark]
    
    x_min = max(0, min(x_coords) - padding)
    y_min = max(0, min(y_coords) - padding)
    x_max = min(width, max(x_coords) + padding)
    y_max = min(height, max(y_coords) + padding)
    
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


def calculate_center_point(landmarks, width, height):
    """
    计算手部关键点的中心点
    Args:
        landmarks: MediaPipe手部关键点
        width: 图像宽度
        height: 图像高度
    Returns:
        center_point: [x, y] 格式的中心点坐标
    """
    x_coords = [landmark.x for landmark in landmarks]
    y_coords = [landmark.y for landmark in landmarks]
    center_x = np.mean(x_coords)
    center_y = np.mean(y_coords)
    # 统一坐标轴
    center_x *= width
    center_y *= height
    return np.array([center_x, center_y], dtype=np.float32)


def detect_hands_in_frame(frame_path, max_num_hands=2, min_detection_confidence=0.1):
    """
    检测单个帧中的手部，返回检测结果
    Args:
        frame_path: 图像文件路径
        max_num_hands: 最大检测手部数量
        min_detection_confidence: 最小检测置信度
    Returns:
        hands_count: 检测到的手部数量
        results: MediaPipe检测结果
    """
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True, 
        max_num_hands=max_num_hands, 
        min_detection_confidence=min_detection_confidence
    )
    
    # 读取图像
    image = cv2.imread(frame_path)
    if image is None:
        return 0, None
        
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    if results.multi_hand_landmarks:
        return len(results.multi_hand_landmarks), results
    else:
        return 0, None


def get_frame_names(video_dir):
    """
    获取目录中所有图像文件名并按数字排序
    Args:
        video_dir: 视频帧目录
    Returns:
        frame_names: 排序后的文件名列表
    """
    frame_names = [f for f in os.listdir(video_dir) if f.endswith('.jpg') or f.endswith('.png')]
    frame_names = sorted(frame_names, key=lambda x: int(re.search(r'\d+', x).group()))
    return frame_names


def find_best_frame_with_hands(video_dir, target_hands=2, max_num_hands=2, min_detection_confidence=0.1):
    """
    自动找到包含指定数量手部的最佳帧
    Args:
        video_dir: 视频帧目录
        target_hands: 目标手部数量
        max_num_hands: 最大检测手部数量
        min_detection_confidence: 最小检测置信度
    Returns:
        best_frame_idx: 最佳帧索引
        best_results: 最佳帧的检测结果
    """
    frame_names = get_frame_names(video_dir)
    
    best_frame_idx = None
    best_hands_count = 0
    best_results = None
    
    print(f"正在检测 {len(frame_names)} 帧中的手部...")
    
    # 遍历所有帧，寻找包含目标数量手部的帧
    for i, frame_name in enumerate(frame_names):
        frame_path = os.path.join(video_dir, frame_name)
        hands_count, results = detect_hands_in_frame(
            frame_path, max_num_hands, min_detection_confidence
        )
        
        if hands_count > 0:
            print(f"第 {i} 帧: 检测到 {hands_count} 只手")
            
            # 如果找到了目标数量的手，直接返回
            if hands_count == target_hands:
                print(f"找到包含 {target_hands} 只手的帧: 第 {i} 帧")
                return i, results
            
            # 记录最佳帧（手数最多的帧）
            if hands_count > best_hands_count:
                best_hands_count = hands_count
                best_frame_idx = i
                best_results = results
    
    if best_frame_idx is not None:
        print(f"最佳帧: 第 {best_frame_idx} 帧，包含 {best_hands_count} 只手")
        return best_frame_idx, best_results
    else:
        raise ValueError("视频中未检测到手部")


def clear_directory(directory):
    """
    清空目录中的所有文件
    Args:
        directory: 要清空的目录路径
    """
    if os.path.exists(directory):
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)


def save_masks(video_segments, mask_output_dir):
    """
    保存视频分割mask到文件
    Args:
        video_segments: 视频分割结果字典
        mask_output_dir: mask输出目录
    Returns:
        total_masks: 保存的mask总数
    """
    os.makedirs(mask_output_dir, exist_ok=True)
    clear_directory(mask_output_dir)
    
    total_masks = 0
    for frame_idx, objects in video_segments.items():
        for obj_id, mask in objects.items():
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask.squeeze(0)
            mask_image = Image.fromarray((mask * 255).astype(np.uint8))
            mask_filename = f"frame_{frame_idx}_obj_{obj_id}.png"
            mask_image.save(os.path.join(mask_output_dir, mask_filename))
            total_masks += 1
    
    return total_masks


def extract_frames_from_video(video_path, output_dir, max_frames=None):
    """
    从视频中提取帧并保存到指定目录
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        max_frames: 最大提取帧数（None表示提取所有帧）
    Returns:
        extracted_frames: 提取的帧文件名列表
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    clear_directory(output_dir)
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frame_count = 0
    extracted_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 如果设置了最大帧数限制
        if max_frames and frame_count >= max_frames:
            break
            
        # 保存帧为JPEG格式 (SAM2要求)
        frame_filename = f"{frame_count:05d}.jpg"  # 使用5位数字格式，从0开始
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        extracted_frames.append(frame_filename)
        
        frame_count += 1
    
    cap.release()
    print(f"从视频中提取了 {frame_count} 帧到 {output_dir}")
    return extracted_frames


# 可视化相关函数
def show_mask(mask, ax, obj_id=None, random_color=False):
    """
    为图片添加掩码可视化
    """
    import matplotlib.pyplot as plt
    
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])])
    else:
        cmap = plt.get_cmap("tab10")
        cmap_index = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_index)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=200):
    """
    可视化点击点
    """
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', 
              s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', 
              s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    """
    可视化边界框
    """
    import matplotlib.pyplot as plt
    
    x0, y0 = box[0], box[1]
    w, h = box[2]-box[0], box[3]-box[1]
    ax.add_patch(plt.Rectangle((x0,y0),w,h,edgecolor='green', facecolor=(0,0,0,0), lw=2))

# --- 几何与向量计算 ---

def calculate_point_distance(p1, p2):
    """计算两点之间的欧氏距离。"""
    if p1 is None or p2 is None:
        return float('inf')
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_direction_to_target(source_point, target_point):
    """计算从源点指向目标点的方向向量。"""
    if source_point is None or target_point is None:
        return None
    return np.array([
        target_point[0] - source_point[0],
        target_point[1] - source_point[1]
    ])

def calculate_cosine_similarity(vec1, vec2):
    """计算两个向量的余弦相似度。"""
    if vec1 is None or vec2 is None:
        return 0.0
    
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def angle_between_points(p_start, p_far, p_end):
    """计算由三个点构成的夹角（p_far是顶点）。"""
    vec_a = np.array(p_start) - np.array(p_far)
    vec_b = np.array(p_end) - np.array(p_far)
    dot_product = np.dot(vec_a, vec_b)
    mag_a = np.linalg.norm(vec_a)
    mag_b = np.linalg.norm(vec_b)
    if mag_a * mag_b == 0:
        return np.pi  # 返回180度
    return np.arccos(np.clip(dot_product / (mag_a * mag_b), -1.0, 1.0))

# --- 运动状态判断 ---

def calculate_velocity(point_history, window_size=3):
    """根据点的历史轨迹计算速度向量。"""
    if len(point_history) < 2:
        return None
    
    recent_points = [p for p in list(point_history)[-window_size:] if p is not None]
    if len(recent_points) < 2:
        return None
    
    start_point = recent_points[0]
    end_point = recent_points[-1]
    time_span = len(recent_points) - 1
    
    if time_span == 0:
        return None
    
    velocity = np.array([
        (end_point[0] - start_point[0]) / time_span,
        (end_point[1] - start_point[1]) / time_span
    ])
    
    return velocity

def calculate_velocity_magnitude(velocity):
    """计算速度向量的大小（速率）。"""
    if velocity is None:
        return 0.0
    return np.linalg.norm(velocity)

def is_distance_decreasing(distance_history, min_frames=2, ratio_threshold=0.95):
    """检查距离是否在持续减小。"""
    if len(distance_history) < min_frames:
        return False
    
    recent_distances = [d for d in list(distance_history)[-min_frames:] if d != float('inf')]
    if len(recent_distances) < min_frames:
        return False
    
    for i in range(1, len(recent_distances)):
        if recent_distances[i] >= recent_distances[i-1] * ratio_threshold:
            return False
    
    return True

def is_distance_increasing(distance_history, min_frames=2, ratio_threshold=1.05):
    """检查距离是否在持续增大。"""
    if len(distance_history) < min_frames:
        return False
    
    recent_distances = [d for d in list(distance_history)[-min_frames:] if d != float('inf')]
    if len(recent_distances) < min_frames:
        return False
    
    for i in range(1, len(recent_distances)):
        if recent_distances[i] <= recent_distances[i-1] * ratio_threshold:
            return False
    
    return True

def is_target_stationary_by_centroid(centroid_history_raw_deque, min_frames_for_check=3, threshold=8.0):
    """通过质心在历史窗口内的移动距离判断目标是否静止。"""
    if len(centroid_history_raw_deque) < min_frames_for_check:
        return False
    
    points_to_compare_raw = [c for c in list(centroid_history_raw_deque)[-min_frames_for_check:] if c is not None]
    if len(points_to_compare_raw) < 2:
        return False

    centroid_start_raw = points_to_compare_raw[0]
    centroid_end_raw = points_to_compare_raw[-1]
    
    distance_moved = calculate_point_distance(centroid_start_raw, centroid_end_raw)
    return distance_moved < threshold

# --- 坐标与数据平滑 ---

def smooth_coordinates(coord_history_deque, window_size=3):
    """对坐标历史进行简单移动平均平滑处理。"""
    if not coord_history_deque or len(coord_history_deque) < 1:
        return coord_history_deque[-1] if coord_history_deque else None

    effective_window_size = min(window_size, len(coord_history_deque))
    recent_coords = [c for c in list(coord_history_deque)[-effective_window_size:] if c is not None]
    
    if not recent_coords:
        non_none_history = [c for c in coord_history_deque if c is not None]
        return non_none_history[-1] if non_none_history else None

    sum_x = sum(c[0] for c in recent_coords)
    sum_y = sum(c[1] for c in recent_coords)
    count = len(recent_coords)
    
    return (int(sum_x / count), int(sum_y / count)) if count > 0 else None

# --- 图像处理与特征提取 ---

def safe_calculate_centroid(mask_array):
    """安全地计算二值掩码的质心。"""
    if mask_array is None or not np.any(mask_array): 
        return None
    if mask_array.dtype != np.uint8: 
        mask_array = mask_array.astype(np.uint8)
    M = cv2.moments(mask_array)
    if M["m00"] == 0: 
        return None
    try:
        return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
    except ZeroDivisionError: 
        return None

def find_fingertips_from_mask(hand_mask, max_fingers=1, min_area=60, min_depth=30, max_angle_deg=80):
    """从手部掩码中提取指尖。"""
    if hand_mask is None or not np.any(hand_mask): 
        return []
    if hand_mask.dtype != np.uint8: 
        hand_mask = hand_mask.astype(np.uint8)
        
    kernel = np.ones((5, 5), np.uint8)
    hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_CLOSE, kernel)
    hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_OPEN, kernel)
    hand_mask = cv2.medianBlur(hand_mask, 5)
    
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: 
        return []
    hand_contour = max(contours, key=cv2.contourArea, default=None)
    if hand_contour is None or cv2.contourArea(hand_contour) < min_area: 
        return []
    epsilon = 0.008 * cv2.arcLength(hand_contour, True)
    approx_contour = cv2.approxPolyDP(hand_contour, epsilon, True)
    if len(approx_contour) < 3: 
        return []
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
    except cv2.error: 
        pass
    if not candidate_fingertips:
        try:
            hull_points = cv2.convexHull(approx_contour, returnPoints=True)
            if hull_points is not None: 
                candidate_fingertips.extend([tuple(p[0]) for p in hull_points])
        except cv2.error: 
            pass
    if not candidate_fingertips and len(hand_contour)>0: 
        candidate_fingertips.append(tuple(hand_contour[hand_contour[:, :, 1].argmin()][0]))
    
    if candidate_fingertips:
        centroid = safe_calculate_centroid(hand_mask)
        if centroid is not None:
            candidate_fingertips = sorted(list(set(candidate_fingertips)), key=lambda p: -((p[0]-centroid[0])**2 + (p[1]-centroid[1])**2))
        else:
            candidate_fingertips = sorted(list(set(candidate_fingertips)), key=lambda p: p[1])
        return candidate_fingertips[:max_fingers]
    return []
