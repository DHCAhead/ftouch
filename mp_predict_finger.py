#!/usr/bin/env python3
"""
自动化手指检测和分割脚本
基于MediaPipe进行手部检测，使用SAM2进行精确的手指分割
右手5根手指分别检测：拇指、食指、中指、无名指、小指
左手只检测一个整体区域（第9个关键点）
总共进行6次推理
"""

import os
import numpy as np
import torch
from PIL import Image
import hydra

# 导入自定义工具函数
from utils import (
    extract_hand_bbox, 
    find_best_frame_with_hands, 
    get_frame_names,
    clear_directory,
    save_masks,
    extract_frames_from_video
)

# 设备配置
if torch.cuda.is_available():
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

# 优化计算性能
if device.type == "cuda":
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    autocast.__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# 加载SAM2模型
from sam2.build_sam import build_sam2_video_predictor

# 初始化 Hydra 并设置配置路径
hydra.core.global_hydra.GlobalHydra.instance().clear()
hydra.initialize(config_path="../sam2/sam2_configs")

sam2_checkpoint = '/root/sam2/checkpoints/sam2.1_hiera_large.pt'
sam2_config = 'sam2.1_hiera_l.yaml'

predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint, device)

# MediaPipe手部关键点配置
# 右手手指配置：每根手指的include和exclude关键点
FINGER_CONFIGS = {
    'right_thumb': {        # 右手拇指
        'include': [1, 2, 3, 4],     # 拇指关键点
        'exclude': [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]  # 其他手指关键点
    },
    'right_index': {        # 右手食指  
        'include': [5, 6, 7, 8],     # 食指关键点
        'exclude': [1, 4, 9, 12, 13, 16, 17, 20]  # 排除的关键点
    },
    'right_middle': {       # 右手中指
        'include': [9, 10, 11, 12],  # 中指关键点
        'exclude': [1, 4, 5, 8, 13, 16, 17, 20]  # 排除的关键点
    },
    'right_ring': {         # 右手无名指
        'include': [13, 14, 15, 16], # 无名指关键点
        'exclude': [1, 4, 5, 8, 9, 12, 17, 20]  # 排除的关键点
    },
    'right_pinky': {        # 右手小指
        'include': [17, 18, 19, 20], # 小指关键点
        'exclude': [1, 4, 5, 8, 9, 12, 13, 16]  # 排除的关键点
    },
    'left_hand': {          # 左手整体
        'include': [9],              # 只包含第9个关键点（中指MCP）
        'exclude': []                # 无需排除任何点
    }
}

# 对象ID分配：右手五根手指 1-5，左手整体 6
FINGER_OBJ_IDS = {
    'right_thumb': 1,
    'right_index': 2, 
    'right_middle': 3,
    'right_ring': 4,
    'right_pinky': 5,
    'left_hand': 6
}


def extract_finger_points(hand_landmarks, finger_config, image_width, image_height):
    """
    从手部关键点提取指定手指的关键点
    Args:
        hand_landmarks: MediaPipe手部关键点
        finger_config: 手指配置（include/exclude点）
        image_width: 图像宽度
        image_height: 图像高度
    Returns:
        points: 关键点数组
        labels: 关键点标签数组（1=正样本，0=负样本）
    """
    include_points = finger_config['include']
    exclude_points = finger_config['exclude']
    
    points = []
    labels = []
    
    for landmark_idx, landmark in enumerate(hand_landmarks.landmark):
        # 转换坐标到图像尺寸
        x = landmark.x * image_width
        y = landmark.y * image_height
        point = np.array([x, y], dtype=np.float32)
        
        if landmark_idx in include_points:
            # 正样本点（包含在手指中）
            points.append(point)
            labels.append(1)
        elif landmark_idx in exclude_points:
            # 负样本点（排除的关键点，添加两次加强排除效果）
            points.extend([point, point])
            labels.extend([0, 0])
    
    if points:
        return np.array(points).reshape(-1, 2), np.array(labels, dtype=np.int32)
    else:
        return None, None


def run_automated_finger_segmentation_from_video(video_path, mask_output_dir, frames_output_dir='/root/sam2/videos/temp_frames'):
    """
    从视频文件直接进行自动化手指检测和分割
    Args:
        video_path: 视频文件路径
        mask_output_dir: mask输出目录
        frames_output_dir: 临时帧存储目录
    """
    print("开始从视频文件进行自动化手指检测和分割...")
    
    # 步骤1: 从视频提取帧
    print("步骤1: 从视频提取帧...")
    try:
        extracted_frames = extract_frames_from_video(video_path, frames_output_dir)
        print(f"成功提取了 {len(extracted_frames)} 帧")
    except Exception as e:
        print(f"视频提取失败: {e}")
        return None
    
    # 步骤2: 自动找到包含手部的最佳帧
    print("步骤2: 自动检测最佳帧...")
    try:
        frame_idx, hand_results = find_best_frame_with_hands(frames_output_dir, target_hands=2)
    except ValueError as e:
        print(f"错误: {e}")
        return None
    
    # 获取帧文件信息
    frame_names = get_frame_names(frames_output_dir)
    
    image_path = os.path.join(frames_output_dir, frame_names[frame_idx])
    frame_image = Image.open(image_path)
    image_width = frame_image.width
    image_height = frame_image.height
    
    print(f"选中帧: {frame_idx}, 图像尺寸: {image_width}x{image_height}")
    
    # 步骤3: 初始化SAM2推理状态
    print("步骤3: 初始化SAM2推理状态...")
    inference_state = predictor.init_state(video_path=frames_output_dir)
    predictor.reset_state(inference_state)
    
    # 步骤4: 处理手部检测结果，为每根手指生成关键点
    print("步骤4: 处理手部检测结果...")
    
    if not hand_results.multi_hand_landmarks:
        print("未检测到手部关键点")
        return None
    
    # 收集所有手指的关键点配置
    all_finger_points = {}
    all_finger_labels = {}
    
    for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
        hand_type = handedness.classification[0].label
        print(f"处理 {hand_type} 手...")
        
        if hand_type == "Right":
            # 处理右手的5根手指
            finger_names = ['right_thumb', 'right_index', 'right_middle', 'right_ring', 'right_pinky']
            for finger_name in finger_names:
                finger_config = FINGER_CONFIGS[finger_name]
                obj_id = FINGER_OBJ_IDS[finger_name]
                
                points, labels = extract_finger_points(hand_landmarks, finger_config, image_width, image_height)
                if points is not None:
                    all_finger_points[obj_id] = points
                    all_finger_labels[obj_id] = labels
                    print(f"  - {finger_name}: 提取了 {len(points)} 个关键点")
                
        elif hand_type == "Left":
            # 处理左手整体
            finger_config = FINGER_CONFIGS['left_hand']
            obj_id = FINGER_OBJ_IDS['left_hand']
            
            points, labels = extract_finger_points(hand_landmarks, finger_config, image_width, image_height)
            if points is not None:
                all_finger_points[obj_id] = points
                all_finger_labels[obj_id] = labels
                print(f"  - 左手整体: 提取了 {len(points)} 个关键点")
    
    if not all_finger_points:
        print("未提取到有效的手指关键点")
        return None
    
    # 步骤5: 向SAM2添加所有手指的关键点
    print("步骤5: 向SAM2添加手指关键点...")
    
    out_obj_ids = []
    for obj_id in all_finger_points:
        _, temp_out_obj_ids, out_mask_logits = predictor.add_new_points(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=all_finger_points[obj_id],
            labels=all_finger_labels[obj_id],
        )
        out_obj_ids.extend(temp_out_obj_ids)
    
    # 打印分配情况
    finger_names = {
        1: "右手拇指", 2: "右手食指", 3: "右手中指", 
        4: "右手无名指", 5: "右手小指", 6: "左手整体"
    }
    
    print(f"成功添加了 {len(all_finger_points)} 个手指/手部区域的关键点:")
    for obj_id in sorted(all_finger_points.keys()):
        print(f"- {finger_names.get(obj_id, f'object{obj_id}')}: object{obj_id}")
    
    # 步骤6: 生成并保存所有帧的mask
    print("步骤6: 生成所有帧的mask...")
    
    # 进行传播并保存mask
    video_segments = {}
    frame_count = 0
    
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"已处理 {frame_count} 帧...")
    
    # 保存所有mask
    total_masks = save_masks(video_segments, mask_output_dir)
    
    print(f"自动化手指分割处理完成！")
    print(f"- 总共处理了 {frame_count} 帧")
    print(f"- 生成了 {total_masks} 个mask")
    print(f"- 对象分配:")
    for obj_id in sorted(all_finger_points.keys()):
        print(f"  object{obj_id}: {finger_names.get(obj_id, f'未知对象{obj_id}')}")
    print(f"- mask已保存到: {mask_output_dir}")
    
    return video_segments


def main():
    """主函数 - 从视频文件自动化处理"""
    print("=" * 50)
    print("SAM2 自动化手指检测和分割")
    print("=" * 50)
    
    # 配置路径
    video_path = '/root/sam2/videos/video_hands.mp4'
    mask_output_dir = '/root/sam2/masks_fingers'
    frames_output_dir = '/root/sam2/videos/temp_frames'
    
    # 检查视频文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 未找到视频文件 {video_path}")
        return
    
    print(f"处理视频文件: {video_path}")
    print(f"手指分割配置:")
    print(f"- 右手拇指 (object1): 包含关键点 {FINGER_CONFIGS['right_thumb']['include']}")
    print(f"- 右手食指 (object2): 包含关键点 {FINGER_CONFIGS['right_index']['include']}")
    print(f"- 右手中指 (object3): 包含关键点 {FINGER_CONFIGS['right_middle']['include']}")
    print(f"- 右手无名指 (object4): 包含关键点 {FINGER_CONFIGS['right_ring']['include']}")
    print(f"- 右手小指 (object5): 包含关键点 {FINGER_CONFIGS['right_pinky']['include']}")
    print(f"- 左手整体 (object6): 包含关键点 {FINGER_CONFIGS['left_hand']['include']}")
    
    # 执行自动化处理
    video_segments = run_automated_finger_segmentation_from_video(
        video_path=video_path,
        mask_output_dir=mask_output_dir,
        frames_output_dir=frames_output_dir
    )
    
    if video_segments:
        total_frames = len(video_segments)
        total_objects = sum(len(objects) for objects in video_segments.values())
        
        # 统计每个对象的mask数量
        object_counts = {}
        for frame_objects in video_segments.values():
            for obj_id in frame_objects.keys():
                object_counts[obj_id] = object_counts.get(obj_id, 0) + 1
        
        print(f"\n处理完成统计:")
        print(f"- 总帧数: {total_frames}")
        print(f"- 总mask数: {total_objects}")
        print(f"- 各对象mask数量:")
        
        finger_names = {
            1: "右手拇指", 2: "右手食指", 3: "右手中指", 
            4: "右手无名指", 5: "右手小指", 6: "左手整体"
        }
        
        for obj_id in sorted(object_counts.keys()):
            count = object_counts[obj_id]
            name = finger_names.get(obj_id, f"object{obj_id}")
            print(f"  {name}: {count} 个mask")
        
        print(f"- 输出目录: {mask_output_dir}")


if __name__ == "__main__":
    main()
