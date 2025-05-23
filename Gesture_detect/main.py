import cv2
import os
import numpy as np
from PIL import Image
from gesture_detector import GestureDetector

def process_video(mask_dir, output_path, frame_rate=30):
    """处理视频并调用手势检测器"""
    # 创建输出目标目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 读取并排序掩码文件
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    mask_files.sort(key=lambda x: (int(x.split('_')[1]), int(x.split('_')[3].split('.')[0])))

    # 获取帧尺寸
    sample_mask = Image.open(os.path.join(mask_dir, mask_files[0]))
    frame_size = sample_mask.size

    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, frame_rate, frame_size)

    # 初始化检测器和缓存
    detector = GestureDetector()
    left_masks = []
    right_masks = []
    current_frame_idx = None

    for mask_file in mask_files:
        frame_idx = int(mask_file.split('_')[1])
        obj_id = int(mask_file.split('_')[3].split('.')[0])
        mask_path = os.path.join(mask_dir, mask_file)
        mask_array = np.array(Image.open(mask_path))

        # 每当帧号切换，就处理上一帧并写入视频
        if current_frame_idx is not None and frame_idx != current_frame_idx:
            if len(left_masks) > 0 and len(right_masks) > 0:
                # 调用手势检测器
                is_touch, touch_point = detector.update(left_masks, right_masks)

                # 合并绘制
                frame = cv2.cvtColor(np.maximum(left_masks[-1], right_masks[-1]), cv2.COLOR_GRAY2BGR)
                if is_touch:
                    cv2.putText(frame, 'TOUCH', (650, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                               6, (255, 255, 255), 8, cv2.LINE_AA)
                    if touch_point is not None:
                        x, y = touch_point.astype(int)
                        cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
                video_writer.write(frame)

        # 更新当前帧
        current_frame_idx = frame_idx
        # 根据手或帧进行追加并维持一定长度
        if obj_id == 1: 
            left_masks.append(mask_array)
            if len(left_masks) > 30:
                left_masks.pop(0)
        elif obj_id == 2: 
            right_masks.append(mask_array)
            if len(right_masks) > 30:
                right_masks.pop(0)

    # 处理最后一帧
    if len(left_masks) > 0 and len(right_masks) > 0:
        is_touch, touch_point = detector.update(left_masks, right_masks)
        frame = cv2.cvtColor(np.maximum(left_masks[-1], right_masks[-1]), cv2.COLOR_GRAY2BGR)
        if is_touch:
            cv2.putText(frame, 'TOUCH', (650, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                       6, (255, 255, 255), 8, cv2.LINE_AA)
            if touch_point is not None:
                x, y = touch_point.astype(int)
                cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)
        video_writer.write(frame)

    # 释放资源
    video_writer.release()
    print(f"视频已保存: {output_path}")

if __name__ == "__main__":
    mask_dir = '/root/sam2/masks_mediapipe'
    output_path = '/root/sam2/output_video_1.mp4'
    process_video(mask_dir, output_path)