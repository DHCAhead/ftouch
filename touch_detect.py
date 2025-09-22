import cv2
import os
from PIL import Image
import numpy as np

mask_dir = '/root/sam2/masks_mediapipe'
video_output_path = '/root/sam2/output_video.avi'
frame_rate = 30

# 确保输出目录存在
os.makedirs(os.path.dirname(video_output_path), exist_ok=True)

mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
mask_files.sort(key=lambda x: (int(x.split('_')[1]), int(x.split('_')[3].split('.')[0])))

sample_mask = Image.open(os.path.join(mask_dir, mask_files[0]))
frame_size = sample_mask.size

fourcc = cv2.VideoWriter_fourcc(*'XVID')
video_writer = cv2.VideoWriter(video_output_path, fourcc, frame_rate, frame_size)

current_frame_idx = -1
combined_mask = None

# 存储两只手的质心位置
left_hand_centroids = []
right_hand_centroids = []

# 点击显示控制
is_touch_displayed = False  # 是否正在显示 "touch"
touch_display_duration = 0  # "touch" 显示的剩余帧数
max_display_duration = 25  # 显示 "touch" 的持续帧数

def calculate_vector_magnitude_and_direction(vector):
    """计算向量的模长和方向"""
    magnitude = np.linalg.norm(vector)
    if magnitude > 0:
        direction = vector / magnitude  # 单位向量表示方向
    else:
        direction = np.zeros_like(vector)
    return magnitude, direction

for mask_file in mask_files:
    frame_idx = int(mask_file.split('_')[1])
    obj_id = int(mask_file.split('_')[3].split('.')[0])

    mask_path = os.path.join(mask_dir, mask_file)
    mask_image = Image.open(mask_path)
    mask_array = np.array(mask_image)

    if frame_idx != current_frame_idx:
        if combined_mask is not None:
            if np.any(combined_mask > 0):
                # 判断点击：如果最近两帧中，两只手的向量接近，并且没有重复显示，则判断为点击
                if len(left_hand_centroids) >= 2 and len(right_hand_centroids) >= 2:
                    # 计算左手和右手的移动向量
                    left_vector = left_hand_centroids[-1] - left_hand_centroids[-2]
                    right_vector = right_hand_centroids[-1] - right_hand_centroids[-2]
                    
                    # 计算向量的模长和方向
                    left_magnitude, left_direction = calculate_vector_magnitude_and_direction(left_vector)
                    right_magnitude, right_direction = calculate_vector_magnitude_and_direction(right_vector)

                    # 排除静止误判，如果两只手有一只没有显著移动，跳过
                    if left_magnitude > 2 and right_magnitude > 2:  # 设定一个最小移动阈值
                        # 判断两只手的向量是否相似
                        direction_similarity = np.dot(left_direction, right_direction)  # 向量点积判断方向相似度
                        magnitude_difference = abs(left_magnitude - right_magnitude)
                        
                        # 如果方向接近（方向相似度接近1）且移动距离接近，则判断为"点击"
                        if direction_similarity > 0.85 and magnitude_difference < 20 and not is_touch_displayed:
                            is_touch_displayed = True  # 标记开始显示 "touch"
                            touch_display_duration = max_display_duration  # 设置显示的持续时间

                # 控制 "touch" 显示的持续时间
                if is_touch_displayed:
                    if touch_display_duration > 0:
                        # 显示 "touch"
                        cv2.putText(combined_mask, 'touch', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                        touch_display_duration -= 1  # 减少显示时间
                    else:
                        is_touch_displayed = False  # 停止显示 "touch"
            
            video_writer.write(cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR))
        combined_mask = np.zeros_like(mask_array)
        current_frame_idx = frame_idx

    # 计算当前帧的质心
    if obj_id == 1:  # 左手
        if np.any(mask_array > 0):  # 检查是否有有效像素
            left_hand_centroid = np.array(np.where(mask_array > 0)).mean(axis=1)
            left_hand_centroids.append(left_hand_centroid)
    elif obj_id == 2:  # 右手
        if np.any(mask_array > 0):  # 检查是否有有效像素
            right_hand_centroid = np.array(np.where(mask_array > 0)).mean(axis=1)
            right_hand_centroids.append(right_hand_centroid)

    combined_mask = np.maximum(combined_mask, mask_array)

# 处理最后一帧
if combined_mask is not None:
    if np.any(combined_mask > 0):
        if len(left_hand_centroids) >= 2 and len(right_hand_centroids) >= 2:
            left_vector = left_hand_centroids[-1] - left_hand_centroids[-2]
            right_vector = right_hand_centroids[-1] - right_hand_centroids[-2]
            
            left_magnitude, left_direction = calculate_vector_magnitude_and_direction(left_vector)
            right_magnitude, right_direction = calculate_vector_magnitude_and_direction(right_vector)
            
            if left_magnitude > 1 and right_magnitude > 1:  # 设定一个最小移动阈值
                direction_similarity = np.dot(left_direction, right_direction)
                magnitude_difference = abs(left_magnitude - right_magnitude)
                
                if direction_similarity > 0.85 and magnitude_difference < 10 and not is_touch_displayed:
                    is_touch_displayed = True
                    touch_display_duration = max_display_duration

        if is_touch_displayed:
            if touch_display_duration > 0:
                cv2.putText(combined_mask, 'touch', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                touch_display_duration -= 1
            else:
                is_touch_displayed = False

    video_writer.write(cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR))

video_writer.release()
print(f"视频已保存到 {video_output_path}")
