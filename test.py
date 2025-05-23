import cv2
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pylab import *
from scipy import ndimage

mask_dir = '/root/sam2/masks_mediapipe'
video_output_path = '/root/sam2/output_video_1.avi'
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

# 滑动窗口存储最近五帧的掩码
left_hand_masks = []
right_hand_masks = []

# 用于存储左右手 IoU 值和帧索引
left_iou_list = []
right_iou_list = []
frame_indices = []

# 点击显示控制
is_touch_displayed = False  # 是否正在显示 "touch"
touch_display_duration = 0  # "touch" 显示的剩余帧数
max_display_duration = 30  # 显示 "touch" 的持续帧数

# 存储最近的帧和掩码
recent_combined_masks = []

def calculate_iou(mask1, mask2):
    """计算两个掩码的交并比（IoU）"""
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    union_sum = np.sum(union)
    if union_sum == 0:
        return 0.0
    iou = np.sum(intersection) / union_sum
    return iou

def is_stationary(masks, threshold=2):
    """判断手是否静止"""
    if len(masks) < 5:
        return False
    avg_diff = np.mean(np.abs(masks[4] - masks[0]))
    return avg_diff < threshold

# 计算掩码的质心变化
def calculate_centroid_change(masks):
    """计算掩码的质心变化"""
    if len(masks) < 5:
        return 0.0
    centroid1 = np.array(ndimage.measurements.center_of_mass(masks[0]))
    centroid2 = np.array(ndimage.measurements.center_of_mass(masks[4]))
    return np.linalg.norm(centroid2 - centroid1)

# 计算掩码质心
def calculate_centroid(mask):
    """计算掩码的质心"""
    return np.array(ndimage.measurements.center_of_mass(mask))

# 状态函数，满足状态的变化才判断为一次点击
def is_start(masks1, masks2):
    """判断开始状态,首先是右手接近左手，接着是右手变化幅度>左手"""
    if len(masks1) < 5 or len(masks2) < 5:
        return False
    if is_stationary(masks1):
        center1 = calculate_centroid(masks1[0])
        center2 = calculate_centroid(masks1[4])
        center3 = calculate_centroid(masks2[0])
        center4 = calculate_centroid(masks2[4])
        
        if np.linalg.norm(center1 - center4) < np.linalg.norm(center1 - center3):
            if calculate_centroid_change(masks2) > calculate_centroid_change(masks1):
                return True
        else:
            return False
    
    return False

def is_touch(masks1, masks2):
    """判断是否符合点击中状态"""
    if len(masks1) < 5 or len(masks2) < 5:
        return False
    if not is_stationary(masks1) and not is_stationary(masks2):
        iou1 = calculate_iou(masks1[0], masks1[4])
        iou2 = calculate_iou(masks2[0], masks2[4])
        if iou1 > 0 and iou2 > 0:
            iou_ratio = iou1 / iou2
            if 0.97 <= iou_ratio <= 1.02:
                return True
            
    return False

def is_end(masks1, masks2):
    """判断结束点击，首先是右手远离左手，接着是右手变化幅度>左手"""
    if len(masks1) < 5 or len(masks2) < 5:
        return False

    if is_stationary(masks1):
        center1 = calculate_centroid(masks1[0])
        center2 = calculate_centroid(masks2[4])
        center2 = calculate_centroid(masks2[4])
        center3 = calculate_centroid(masks2[0])
        
        if np.linalg.norm(center1 - center2) > np.linalg.norm(center1 - center3):
            if calculate_centroid_change(masks2) > calculate_centroid_change(masks1):
                return True
        else:
            return False


# 遍历所有掩码
for mask_file in mask_files:
    frame_idx = int(mask_file.split('_')[1])
    obj_id = int(mask_file.split('_')[3].split('.')[0])

    mask_path = os.path.join(mask_dir, mask_file)
    mask_image = Image.open(mask_path)
    mask_array = np.array(mask_image)

    if frame_idx != current_frame_idx:
        if combined_mask is not None:
            if np.any(combined_mask > 0):
                # 判断点击：如果当前帧与五帧后的交并比接近1，则判断为点击
                if len(left_hand_masks) >= 5 and len(right_hand_masks) >= 5:
                    left_iou = calculate_iou(left_hand_masks[0], left_hand_masks[4])
                    right_iou = calculate_iou(right_hand_masks[0], right_hand_masks[4])

                    # 存储 IoU 值和帧索引
                    left_iou_list.append(left_iou)
                    right_iou_list.append(right_iou)
                    frame_indices.append(current_frame_idx)

                    # 判断两只手的掩码相似度
                    if left_iou > 0 and right_iou > 0:
                        iou_ratio = left_iou / right_iou
                        if 0.97 <= iou_ratio <= 1.02 and not is_touch_displayed:
                            if not is_stationary(left_hand_masks) and not is_stationary(right_hand_masks):
                                is_touch_displayed = True  # 标记开始显示 "touch"
                                touch_display_duration = max_display_duration  # 设置显示的持续时间

                                # 回溯之前的十帧并添加 "touch" 标记
                                for i in range(min(10, len(recent_combined_masks))):
                                    cv2.putText(recent_combined_masks[-(i+1)], 'touch', (650, 150), cv2.FONT_HERSHEY_SIMPLEX, 6, (255, 255, 255), 8, cv2.LINE_AA)

                # 控制 "touch" 显示的持续时间
                if is_touch_displayed:
                    if touch_display_duration > 0:
                        # 显示 "touch"
                        cv2.putText(combined_mask, 'touch', (650, 150), cv2.FONT_HERSHEY_SIMPLEX, 6, (255, 255, 255), 8, cv2.LINE_AA)
                        touch_display_duration -= 1  # 减少显示时间
                    else:
                        is_touch_displayed = False  # 停止显示 "touch"

            video_writer.write(cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR))
            recent_combined_masks.append(combined_mask.copy())
            if len(recent_combined_masks) > 10:
                recent_combined_masks.pop(0)
        combined_mask = np.zeros_like(mask_array)
        current_frame_idx = frame_idx

    # 计算当前帧的掩码
    if obj_id == 1:  # 左手
        left_hand_masks.append(mask_array)
        if len(left_hand_masks) > 5:
            left_hand_masks.pop(0)
    elif obj_id == 2:  # 右手
        right_hand_masks.append(mask_array)
        if len(right_hand_masks) > 5:
            right_hand_masks.pop(0)

    combined_mask = np.maximum(combined_mask, mask_array)

# 处理最后一帧
if combined_mask is not None:
    if np.any(combined_mask > 0):
        if len(left_hand_masks) >= 5 and len(right_hand_masks) >= 5:
            left_iou = calculate_iou(left_hand_masks[0], left_hand_masks[4])
            right_iou = calculate_iou(right_hand_masks[0], right_hand_masks[4])

            # 存储 IoU 值和帧索引
            left_iou_list.append(left_iou)
            right_iou_list.append(right_iou)
            frame_indices.append(current_frame_idx)

            if left_iou > 0 and right_iou > 0:
                iou_ratio = left_iou / right_iou
                if 0.9 <= iou_ratio <= 1.1 and not is_touch_displayed:
                    if not is_stationary(left_hand_masks) and not is_stationary(right_hand_masks):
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

# 绘制左右手 IoU 变化曲线图
plt.figure(figsize=(12, 6))
plt.plot(frame_indices, left_iou_list, label='Left Hand IoU', color='blue')
plt.plot(frame_indices, right_iou_list, label='Right Hand IoU', color='red')
plt.xlabel('Time(Frame Index)')
plt.ylabel('The Value of IoU')
plt.title('Left and right hand IoU over time plot')
plt.legend()
plt.show()