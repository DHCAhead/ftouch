#!/usr/bin/env python3
"""
SAM2 自动化手臂分割系统

本项目基于SAM2 (Segment Anything Model 2) 和 MediaPipe 实现视频中手臂区域的自动化分割。

系统架构:
1. 视频预处理: 自动将视频分割为帧序列
2. 手部检测: 使用MediaPipe进行双手检测和关键点提取
3. 掩码生成: 使用SAM2进行精确的手部区域分割
4. 掩码传播: 将分割结果传播到整个视频序列
5. 后处理: 自动生成MediaPipe风格掩码，并计算手臂区域

输出目录结构:
- masks_arm/right_hand/: 右手完整掩码（包含手臂）
- masks_arm/left_hand/: 左手掩码（可选）
- masks_arm/right_hand_only/: MediaPipe风格右手掌掩码（自动生成）
- masks_arm/arm/: 手臂区域掩码（right_hand - right_hand_only）

核心算法:
手臂掩码 = SAM2完整右手掩码 - 自动生成的MediaPipe右手掌掩码
"""

import os
import numpy as np
import torch
from PIL import Image
import hydra
import mediapipe as mp
import cv2
import re
import shutil

def setup_device():
    """设置计算设备"""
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
    
    return device

def initialize_sam2_model(device):
    """初始化SAM2模型"""
    # 加载模型
    from sam2.build_sam import build_sam2_video_predictor

    # 初始化 Hydra 并设置配置路径
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    hydra.initialize(config_path="../sam2/sam2_configs")

    sam2_checkpoint = '/root/sam2/checkpoints/sam2.1_hiera_large.pt'
    sam2_config = 'sam2.1_hiera_l.yaml'

    predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint, device)
    return predictor

def process_hand_landmarks(detection_results, detected_hands, target_hand_type, image_width, image_height, point_config):
    """为SAM2处理指定类型的手部关键点"""
    print(f"处理 {target_hand_type} 手部关键点...")
    
    # 获取配置
    if target_hand_type == 'Right':
        include_points = point_config['right_hand_include']
        exclude_points = point_config['right_hand_exclude']
    else:
        include_points = point_config['left_hand_include']
        exclude_points = point_config['left_hand_exclude']
    
    points = {}
    labels = {}
    
    # 根据手部类型分配固定的对象ID：右手=1，左手=2
    if target_hand_type == 'Right':
        ann_obj_id = 1
    elif target_hand_type == 'Left':
        ann_obj_id = 2
    else:
        ann_obj_id = 1  # 默认值
    
    if not detection_results.multi_hand_landmarks:
        return points, labels
    
    # 处理检测到的手部
    for hand_landmarks, handedness in zip(
        detection_results.multi_hand_landmarks, 
        detection_results.multi_handedness
    ):
        hand_type = handedness.classification[0].label
        
        if hand_type == target_hand_type:
            hand_points = []
            hand_labels = []
            
            for landmark_idx, landmark in enumerate(hand_landmarks.landmark):
                # 转换坐标到图像尺寸
                x = landmark.x * image_width
                y = landmark.y * image_height
                point = np.array([x, y], dtype=np.float32)
                
                # 根据配置设置标签
                if landmark_idx in exclude_points:
                    label = 0  # 负样本点
                    hand_points.extend([point, point])
                    hand_labels.extend([label, label])
                elif landmark_idx in include_points:
                    label = 1  # 正样本点
                    hand_points.append(point)
                    hand_labels.append(label)
            
            # 添加到结果字典
            if hand_points:
                points[ann_obj_id] = np.array(hand_points).reshape(-1, 2)
                labels[ann_obj_id] = np.array(hand_labels, dtype=np.int32)
                print(f"{target_hand_type} 手分配到 object{ann_obj_id}")
                ann_obj_id += 1  # 为同一类型的多个手部预留（虽然通常不会发生）
        
    return points, labels

def generate_hand_masks(predictor, inference_state, points, labels, hand_type, frame_idx, output_dirs, frame_image):
    """生成手部掩码"""
    from utils import clear_directory, save_masks
    
    if not points:
        print(f"{hand_type} 手无有效关键点，跳过掩码生成")
        return [], 0
        
    print(f"生成 {hand_type} 手部掩码...")
    
    # 配置输出目录
    mask_dir = output_dirs[f'{hand_type.lower()}_hand']
    os.makedirs(mask_dir, exist_ok=True)
    clear_directory(mask_dir)
    
    out_obj_ids = []
    
    # 添加关键点到SAM2
    for obj_id in points:
        _, temp_out_obj_ids, out_mask_logits = predictor.add_new_points(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=points[obj_id],
            labels=labels[obj_id],
        )
        out_obj_ids.extend(temp_out_obj_ids)
    
    # 生成预览已禁用 - 专注于掩码生成处理
    
    # 传播并保存掩码（使用utils通用函数）
    print(f"传播 {hand_type} 手掩码到全视频序列...")
    video_segments = {}
    
    # 传播掩码
    for out_frame_idx, temp_out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(temp_out_obj_ids)
        }
    
    # 使用utils函数保存掩码
    mask_count = save_masks(video_segments, mask_dir)
    print(f"{hand_type} 手掩码生成完成: {mask_count} 个掩码")
    
    return out_obj_ids, mask_count

def generate_mediapipe_hand_masks(predictor, video_dir, frame_idx, results, image_width, image_height, output_dirs):
    """使用MediaPipe检测结果生成右手掩码"""
    from utils import clear_directory, save_masks, extract_hand_bbox
    
    print("使用MediaPipe检测结果生成右手掩码...")
    
    mediapipe_output_dir = output_dirs['right_hand_only']
    os.makedirs(mediapipe_output_dir, exist_ok=True)
    clear_directory(mediapipe_output_dir)
    
    # 提取右手边界框
    right_hand_bbox = None
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            if handedness.classification[0].label == 'Right':
                right_hand_bbox = extract_hand_bbox(hand_landmarks, image_width, image_height)
                print(f"提取右手边界框: [{right_hand_bbox[0]:.1f}, {right_hand_bbox[1]:.1f}, {right_hand_bbox[2]:.1f}, {right_hand_bbox[3]:.1f}]")
                break
    
    if right_hand_bbox is None:
        print("未找到右手边界框")
        return mediapipe_output_dir
    
    # 初始化新的推理状态用于MediaPipe掩码生成
    mp_inference_state = predictor.init_state(video_path=video_dir)
    predictor.reset_state(mp_inference_state)
    
    # 添加边界框到SAM2并传播掩码
    _, out_obj_ids, _ = predictor.add_new_points_or_box(
        inference_state=mp_inference_state,
        frame_idx=frame_idx,
        obj_id=1,
        box=right_hand_bbox.reshape(1, -1),
    )
    
    print("成功添加右手边界框到SAM2，开始传播掩码...")
    
    # 传播并保存MediaPipe掩码
    mp_video_segments = {}
    for out_frame_idx, temp_out_obj_ids, out_mask_logits in predictor.propagate_in_video(mp_inference_state):
        mp_video_segments[out_frame_idx] = {
            temp_out_obj_ids[0]: (out_mask_logits[0] > 0.0).cpu().numpy()
        }
    
    # 使用utils函数保存掩码
    mp_mask_count = save_masks(mp_video_segments, mediapipe_output_dir)
    print(f"MediaPipe风格掩码生成完成: {mp_mask_count} 个掩码，保存到: {mediapipe_output_dir}")
    
    return mediapipe_output_dir

def collect_mask_files(directory):
    """收集指定目录中的掩码文件"""
    if not os.path.exists(directory):
        return [], set()
    
    files = [f for f in os.listdir(directory) if f.endswith('.png')]
    frames = {f.split('_')[1] for f in files}
    return files, frames

def generate_arm_masks(predictor, video_dir, frame_idx, results, image_width, image_height, output_dirs):
    """生成右手手臂掩码（右手掩码 - 自动生成的MediaPipe手部掩码）"""
    from utils import clear_directory
    
    print("开始右手手臂掩码生成处理")
    
    # 生成MediaPipe风格的右手掩码
    mediapipe_dir = generate_mediapipe_hand_masks(predictor, video_dir, frame_idx, results, image_width, image_height, output_dirs)
    
    # 收集掩码文件
    right_hand_dir = output_dirs['right_hand']
    arm_output_dir = output_dirs['arm']
    
    # 创建输出目录
    os.makedirs(arm_output_dir, exist_ok=True)
    clear_directory(arm_output_dir)
    
    # 收集右手和MediaPipe掩码文件
    right_files, right_frames = collect_mask_files(right_hand_dir)
    mediapipe_files, mediapipe_frames = collect_mask_files(mediapipe_dir)
    
    if not right_frames:
        print("未找到右手掩码文件")
        return 0
    
    print(f"找到 {len(right_files)} 个右手掩码，{len(mediapipe_files)} 个MediaPipe掩码")
    
    # 处理每一帧
    processed_count = 0
    for frame_num in sorted(right_frames, key=int):
        # 读取右手掩码
        right_file = next((f for f in right_files if f.split('_')[1] == frame_num), None)
        if not right_file:
            continue
            
        right_path = os.path.join(right_hand_dir, right_file)
        right_mask = np.array(Image.open(right_path).convert('L'), dtype=np.float32) / 255.0
        
        # 处理MediaPipe掩码
        if frame_num in mediapipe_frames:
            mp_file = next((f for f in mediapipe_files if f.split('_')[1] == frame_num), None)
            if mp_file:
                mp_path = os.path.join(mediapipe_dir, mp_file)
                mp_mask = np.array(Image.open(mp_path).convert('L'), dtype=np.float32) / 255.0
                # 执行相减操作（右手掩码 - MediaPipe手部 = 右手手臂）
                arm_mask = np.maximum(right_mask - mp_mask, 0)
            else:
                arm_mask = right_mask
        else:
            # 如果没有对应的MediaPipe掩码，使用原始右手掩码
            arm_mask = right_mask
        
        # 保存结果
        arm_mask_uint8 = (arm_mask * 255).astype(np.uint8)
        output_path = os.path.join(arm_output_dir, f"frame_{frame_num}_obj_1.png")
        Image.fromarray(arm_mask_uint8).save(output_path)
        processed_count += 1
    
    print(f"右手手臂掩码生成完成: {processed_count} 个掩码")
    return processed_count

def main(video_path='/root/sam2/videos/video_arms.mp4', frame_idx=None):
    """主函数"""
    # 从utils导入可视化和辅助函数
    from utils import (
        calculate_center_point,
        get_frame_names,
        detect_hands_in_frame,
        clear_directory,
        save_masks,
        extract_hand_bbox,
        extract_frames_from_video,
        find_best_frame_with_hands
    )

    print("Successfully imported all utility functions including video processing functions.")

    # ============ 设备初始化 ============
    device = setup_device()
    
    # ============ 模型初始化 ============
    predictor = initialize_sam2_model(device)
    
    # ============ 配置和初始化 ============
    print(f"视频文件: {video_path}")

    # 检查视频文件存在性
    if not os.path.exists(video_path):
        print(f"错误：视频文件不存在: {video_path}")
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # 设置临时帧提取目录
    temp_frames_dir = '/root/sam2/temp_frames'
    print(f"临时帧目录: {temp_frames_dir}")

    # 使用utils函数从视频中提取帧
    print("正在从视频中提取帧...")
    try:
        extracted_frames = extract_frames_from_video(video_path, temp_frames_dir)
        frame_names = extracted_frames
        print(f"成功提取 {len(frame_names)} 个帧")
    except Exception as e:
        print(f"提取帧失败: {e}")
        raise

    # 更新video_dir为临时帧目录
    video_dir = temp_frames_dir

    # 用于保存检测结果的变量
    best_frame_results = None

    # 自动选择最佳帧（如果frame_idx为None）或使用指定帧
    if frame_idx is None:
        print("自动检测包含手部的最佳帧...")
        try:
            frame_idx, best_frame_results = find_best_frame_with_hands(video_dir, target_hands=2)
            print(f"自动选择最佳帧: {frame_idx}")
            print("已获取最佳帧的手部检测结果，无需重复检测")
        except ValueError as e:
            print(f"自动检测失败: {e}")
            frame_idx = 0
            print("使用第一帧作为默认选择")
            best_frame_results = None  # 需要重新检测
    else:
        # 确保索引有效
        if frame_idx >= len(frame_names):
            frame_idx = 0
            print(f"帧索引超出范围，使用第一帧: {frame_idx}")
        best_frame_results = None  # 手动指定帧时需要重新检测

    # 设置图像路径和尺寸
    image_path = os.path.join(video_dir, frame_names[frame_idx])
    frame_image = Image.open(image_path)
    image_width = frame_image.width
    image_height = frame_image.height

    print(f"使用帧: {frame_idx} - {frame_names[frame_idx]}")
    print(f"图像尺寸: {image_width} x {image_height}")

    # 预览功能已禁用 - 专注于处理效率

    # ============ SAM2 推理引擎初始化 ============
    print("初始化SAM2视频分割推理引擎...")

    try:
        # 初始化推理状态
        inference_state = predictor.init_state(video_path=video_dir)
        print("SAM2推理状态初始化成功")
        
        # 验证推理状态
        if inference_state is None:
            raise RuntimeError("推理状态初始化失败")
            
        print(f"推理引擎已就绪，视频路径: {video_dir}")
        
    except Exception as e:
        error_msg = f"SAM2推理引擎初始化失败: {str(e)}"
        print(error_msg)
        raise RuntimeError(error_msg)

    # ============ 推理状态重置 ============
    print("重置SAM2推理状态...")
    try:
        predictor.reset_state(inference_state)
        print("推理状态重置完成，准备开始新的分割任务")
    except Exception as e:
        print(f"推理状态重置失败: {e}")
        raise

    # ============ MediaPipe 手部检测引擎 ============
    print("启动MediaPipe手部检测...")

    # 配置参数
    max_num_hands = 2
    min_detection_confidence = 0.1

    # 检查是否已有检测结果（从find_best_frame_with_hands获得）
    if best_frame_results is not None:
        print("使用已有的最佳帧检测结果，避免重复检测")
        results = best_frame_results
        # 计算检测到的手部数量
        hands_count = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
    else:
        print("执行手部检测...")
        # 执行手部检测（使用utils通用函数）
        hands_count, results = detect_hands_in_frame(
            image_path, 
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence
        )

    if hands_count == 0:
        print("未在参考帧中检测到手部")
        raise ValueError("未检测到手部")

    # 分析检测结果
    detected_hands = []
    if results.multi_handedness:
        for handedness in results.multi_handedness:
            hand_type = handedness.classification[0].label
            confidence = handedness.classification[0].score
            detected_hands.append(hand_type)
            print(f"检测到 {hand_type} 手，置信度: {confidence:.3f}")

    print(f"手部检测完成，将处理 {hands_count} 只手的分割任务")

    # 可视化功能已禁用 - 专注于处理效率

    # ============ 自动化手部分割处理引擎 ============

    # 配置输出目录
    output_dirs = {
        'right_hand': '/root/sam2/masks_arm/right_hand',
        'left_hand': '/root/sam2/masks_arm/left_hand',
        'right_hand_only': '/root/sam2/masks_arm/right_hand_only',
        'arm': '/root/sam2/masks_arm/arm'
    }

    # 配置手部关键点
    point_config = {
        'right_hand_include': [0],  # 关键关节点
        'right_hand_exclude': [],  # 排除的点
        'left_hand_include': [0],
        'left_hand_exclude': []
    }

    print("手部分割处理引擎初始化完成")

    # ============ 右手自动化分割处理 ============
    print("开始右手分割处理")

    # 检查是否检测到右手
    if 'Right' not in detected_hands:
        print("未检测到右手，无法生成手臂掩码")
        print("程序退出")
        raise ValueError("未检测到右手")
    else:
        # 处理右手关键点
        points, labels = process_hand_landmarks(results, detected_hands, 'Right', image_width, image_height, point_config)
        
        if not points:
            print("右手关键点处理失败，无法生成手臂掩码")
            raise ValueError("右手关键点处理失败")
        else:
            print("右手关键点处理成功")

    # ============ 右手掩码生成和传播 ============
    # 生成并保存右手掩码
    right_hand_out_obj_ids, right_hand_mask_count = generate_hand_masks(
        predictor, inference_state, points, labels, "Right", frame_idx, output_dirs, frame_image
    )
    print(f"右手处理完成: {right_hand_mask_count} 个掩码")

    # ============ 推理状态重置（准备左手处理） ============
    print("重置推理状态，准备左手处理")
    predictor.reset_state(inference_state)

    # ============ 左手自动化分割处理 ============
    print("开始左手分割处理")

    # 检查是否检测到左手
    if 'Left' not in detected_hands:
        print("未检测到左手，跳过左手处理")
        left_hand_processed = False
        left_hand_out_obj_ids = []
        left_hand_mask_count = 0
    else:
        # 处理左手关键点
        points, labels = process_hand_landmarks(results, detected_hands, 'Left', image_width, image_height, point_config)
        
        if not points:
            print("左手关键点处理失败")
            left_hand_processed = False
            left_hand_out_obj_ids = []
            left_hand_mask_count = 0
        else:
            left_hand_processed = True
            print("左手关键点处理成功")

    # ============ 左手掩码生成和传播 ============
    if left_hand_processed:
        # 生成并保存左手掩码
        left_hand_out_obj_ids, left_hand_mask_count = generate_hand_masks(
            predictor, inference_state, points, labels, "Left", frame_idx, output_dirs, frame_image
        )
        print(f"左手处理完成: {left_hand_mask_count} 个掩码")
    else:
        left_hand_out_obj_ids = []
        left_hand_mask_count = 0

    # ============ 自动化掩码后处理模块 ============
    print("掩码后处理模块初始化完成")

    # ============ 手臂掩码生成和处理完成 ============
    # 执行手臂掩码生成
    arm_processed_count = generate_arm_masks(predictor, video_dir, frame_idx, results, image_width, image_height, output_dirs)

    # ============ 处理结果统计 ============
    print("="*60)
    print("SAM2 自动化手臂分割系统 - 处理完成")
    print("="*60)

    # 输出统计信息
    print("处理统计:")
    print(f"  - 总处理帧数: {len(frame_names)}")
    print(f"  - 参考帧索引: {frame_idx}")
    print(f"  - 检测到的手部: {', '.join(detected_hands) if detected_hands else '无'}")
    print(f"  - 右手掩码数: {right_hand_mask_count}")
    print(f"  - 左手掩码数: {left_hand_mask_count}")
    print(f"  - 手臂掩码数: {arm_processed_count}")

    # 输出目录信息
    print("\n输出目录:")
    for dir_type, dir_path in output_dirs.items():
        if dir_type == 'total_hand':  # 跳过total_hand目录，因为不再需要
            continue
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) if f.endswith('.png')])
            print(f"  - {dir_type.replace('_', ' ').title()}: {dir_path} ({file_count} 文件)")

    # ============ 清理临时文件 ============
    print("\n清理临时文件...")
    try:
        if os.path.exists(temp_frames_dir):
            shutil.rmtree(temp_frames_dir)
            print(f"已清理临时帧目录: {temp_frames_dir}")
    except Exception as e:
        print(f"清理临时文件时出错: {e}")

    print("\n自动化手臂分割系统处理完成。")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='SAM2 自动化手臂分割系统')
    parser.add_argument('--video_path', type=str, default='/root/sam2/videos/video_arms.mp4',
                       help='输入视频文件路径')
    parser.add_argument('--frame_idx', type=int, default=None,
                       help='指定处理的帧索引，None表示自动检测最佳帧')
    
    args = parser.parse_args()
    
    main(video_path=args.video_path, frame_idx=args.frame_idx)
