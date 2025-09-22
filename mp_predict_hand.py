#!/usr/bin/env python3
"""
自动化手部检测和分割脚本
基于MediaPipe进行手部检测，使用SAM2进行精确分割
参考自动化流水线思路，简化处理流程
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


def run_automated_hand_segmentation_from_video(video_path, mask_output_dir, frames_output_dir='/root/sam2/videos/temp_frames'):
    """
    从视频文件直接进行自动化手部检测和分割
    Args:
        video_path: 视频文件路径
        mask_output_dir: mask输出目录
        frames_output_dir: 临时帧存储目录
    """
    print("开始从视频文件进行自动化手部检测和分割...")
    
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
    
    # 步骤4: 提取手部边界框
    print("步骤4: 提取手部边界框...")
    hand_bboxes = {}  # 改为字典，键为手部类型，值为边界框
    
    if hand_results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
            bbox = extract_hand_bbox(hand_landmarks, image_width, image_height)
            hand_type = handedness.classification[0].label
            hand_bboxes[hand_type] = bbox
            
            print(f"检测到 {hand_type} 手，边界框: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
    
    if not hand_bboxes:
        print("未检测到有效的手部边界框")
        return None
    
    # 步骤5: 添加边界框到SAM2
    print("步骤5: 添加边界框到SAM2...")
    boxes = {}
    
    # 根据手部类型分配固定的对象ID：右手=1，左手=2
    for hand_type, bbox in hand_bboxes.items():
        if hand_type == "Right":
            obj_id = 1
        elif hand_type == "Left":
            obj_id = 2
        else:
            continue  # 跳过未知类型
        
        boxes[obj_id] = bbox.reshape(1, -1)
        print(f"{hand_type} 手分配到 object{obj_id}")
    
    out_obj_ids = []
    for obj_id in boxes:
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            box=boxes[obj_id],
        )
    
    print(f"成功添加了 {len(boxes)} 个手部边界框")
    for obj_id in boxes:
        hand_type = "右手" if obj_id == 1 else "左手"
        print(f"- {hand_type}: object{obj_id}")
    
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
    
    print(f"自动化处理完成！")
    print(f"- 总共处理了 {frame_count} 帧")
    print(f"- 生成了 {total_masks} 个mask")
    print(f"- mask已保存到: {mask_output_dir}")
    
    return video_segments


def main():
    """主函数 - 从视频文件自动化处理"""
    print("=" * 50)
    print("SAM2 自动化手部检测和分割")
    print("=" * 50)
    
    # 配置路径
    video_path = '/root/sam2/videos/video_hands.mp4'
    mask_output_dir = '/root/sam2/masks_hands'
    frames_output_dir = '/root/sam2/videos/temp_frames'
    
    # 检查视频文件是否存在
    if not os.path.exists(video_path):
        print(f"错误: 未找到视频文件 {video_path}")
        return
    
    print(f"处理视频文件: {video_path}")
    
    # 执行自动化处理
    video_segments = run_automated_hand_segmentation_from_video(
        video_path=video_path,
        mask_output_dir=mask_output_dir,
        frames_output_dir=frames_output_dir
    )
    
    if video_segments:
        total_frames = len(video_segments)
        total_objects = sum(len(objects) for objects in video_segments.values())
        print(f"\n处理完成统计:")
        print(f"- 总帧数: {total_frames}")
        print(f"- 总mask数: {total_objects}")
        print(f"- 输出目录: {mask_output_dir}")


if __name__ == "__main__":
    main()
