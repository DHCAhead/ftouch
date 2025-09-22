import cv2
import numpy as np
from stable_mediapipe import StableHandDetector
from typing import Dict, List, Tuple
import json

class AdvancedStableHandDetector(StableHandDetector):
    """
    高级稳定手部检测器
    专门处理手部重合、遮挡等复杂场景
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # 增强参数
        self.overlap_threshold = 80.0  # 重合判断阈值
        self.occlusion_threshold = 0.3  # 遮挡判断阈值
        self.temporal_consistency_weight = 0.7  # 时间一致性权重
        
        # 手部状态跟踪
        self.hand_states = {}  # 存储每只手的状态
        self.overlap_detected = False
        self.frame_count = 0
        
        # 预测模型
        self.motion_predictors = {}  # 运动预测器
        
    def _detect_hand_overlap(self, hands_data: List[Dict]) -> bool:
        """检测手部是否重合"""
        if len(hands_data) < 2:
            return False
        
        # 计算手部中心点
        centers = []
        for hand in hands_data:
            landmarks = hand['landmarks']
            center = np.mean(landmarks, axis=0)
            centers.append(center)
        
        # 检查任意两只手的距离
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                distance = np.linalg.norm(centers[i] - centers[j])
                if distance < self.overlap_threshold:
                    return True
        
        return False
    
    def _calculate_overlap_ratio(self, hand1_landmarks: np.ndarray, 
                               hand2_landmarks: np.ndarray) -> float:
        """计算两只手的重合比例"""
        # 计算每只手的边界框
        bbox1 = self._get_bounding_box(hand1_landmarks)
        bbox2 = self._get_bounding_box(hand2_landmarks)
        
        # 计算重合区域
        overlap_area = self._calculate_bbox_overlap(bbox1, bbox2)
        
        # 计算重合比例
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        if area1 == 0 or area2 == 0:
            return 0.0
        
        overlap_ratio = overlap_area / min(area1, area2)
        return overlap_ratio
    
    def _get_bounding_box(self, landmarks: np.ndarray) -> Tuple[int, int, int, int]:
        """获取关键点的边界框"""
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        return (int(np.min(x_coords)), int(np.min(y_coords)),
                int(np.max(x_coords)), int(np.max(y_coords)))
    
    def _calculate_bbox_overlap(self, bbox1: Tuple[int, int, int, int], 
                              bbox2: Tuple[int, int, int, int]) -> float:
        """计算两个边界框的重合面积"""
        x1_max = max(bbox1[0], bbox2[0])
        y1_max = max(bbox1[1], bbox2[1])
        x2_min = min(bbox1[2], bbox2[2])
        y2_min = min(bbox1[3], bbox2[3])
        
        if x2_min <= x1_max or y2_min <= y1_max:
            return 0.0
        
        return (x2_min - x1_max) * (y2_min - y1_max)
    
    def _predict_motion(self, hand_id: str, landmarks: np.ndarray) -> np.ndarray:
        """基于历史数据预测手部运动"""
        if hand_id not in self.motion_predictors:
            self.motion_predictors[hand_id] = {
                'positions': [],
                'velocities': [],
                'accelerations': []
            }
        
        predictor = self.motion_predictors[hand_id]
        
        # 存储当前位置
        current_center = np.mean(landmarks, axis=0)
        predictor['positions'].append(current_center)
        
        # 保持历史长度
        max_history = 10
        if len(predictor['positions']) > max_history:
            predictor['positions'] = predictor['positions'][-max_history:]
        
        # 计算速度和加速度
        if len(predictor['positions']) >= 2:
            velocity = predictor['positions'][-1] - predictor['positions'][-2]
            predictor['velocities'].append(velocity)
            
            if len(predictor['velocities']) > max_history:
                predictor['velocities'] = predictor['velocities'][-max_history:]
        
        if len(predictor['velocities']) >= 2:
            acceleration = predictor['velocities'][-1] - predictor['velocities'][-2]
            predictor['accelerations'].append(acceleration)
            
            if len(predictor['accelerations']) > max_history:
                predictor['accelerations'] = predictor['accelerations'][-max_history:]
        
        # 预测下一帧位置
        if len(predictor['velocities']) > 0:
            predicted_center = current_center + predictor['velocities'][-1]
            
            if len(predictor['accelerations']) > 0:
                predicted_center += 0.5 * predictor['accelerations'][-1]
            
            # 根据预测中心调整关键点
            offset = predicted_center - current_center
            predicted_landmarks = landmarks + offset
            
            return predicted_landmarks
        
        return landmarks
    
    def _apply_temporal_consistency(self, current_landmarks: np.ndarray,
                                  hand_id: str) -> np.ndarray:
        """应用时间一致性约束"""
        if hand_id not in self.landmark_history or len(self.landmark_history[hand_id]) == 0:
            return current_landmarks
        
        history = self.landmark_history[hand_id]
        
        # 使用多帧历史数据进行时间平滑
        if len(history) >= 3:
            # 计算历史趋势
            recent_frames = list(history)[-3:]
            
            # 指数衰减权重
            weights = np.array([0.2, 0.3, 0.5])  # 越近的帧权重越大
            
            # 加权平均
            weighted_landmarks = np.zeros_like(current_landmarks)
            for i, frame_landmarks in enumerate(recent_frames):
                weighted_landmarks += weights[i] * frame_landmarks
            
            # 与当前检测结果融合
            consistency_weight = self.temporal_consistency_weight
            if self.overlap_detected:
                consistency_weight = min(0.9, consistency_weight + 0.2)  # 重合时增加一致性权重
            
            stable_landmarks = (consistency_weight * weighted_landmarks + 
                              (1 - consistency_weight) * current_landmarks)
            
            return stable_landmarks
        
        return current_landmarks
    
    def _handle_occlusion(self, hands_data: List[Dict]) -> List[Dict]:
        """处理手部遮挡情况"""
        if len(hands_data) < 2:
            return hands_data
        
        # 检测哪只手被遮挡
        occluded_hands = []
        visible_hands = []
        
        for i, hand in enumerate(hands_data):
            # 计算关键点的可见性分数
            visibility_score = self._calculate_visibility_score(hand['landmarks'])
            
            if visibility_score < self.occlusion_threshold:
                occluded_hands.append(i)
            else:
                visible_hands.append(i)
        
        # 对于被遮挡的手，使用预测和历史数据
        for occluded_idx in occluded_hands:
            hand_id = hands_data[occluded_idx]['id']
            
            # 使用运动预测
            predicted_landmarks = self._predict_motion(
                hand_id, hands_data[occluded_idx]['landmarks']
            )
            
            # 应用时间一致性
            stable_landmarks = self._apply_temporal_consistency(
                predicted_landmarks, hand_id
            )
            
            hands_data[occluded_idx]['landmarks'] = stable_landmarks
            hands_data[occluded_idx]['confidence'] *= 0.8  # 降低置信度
        
        return hands_data
    
    def _calculate_visibility_score(self, landmarks: np.ndarray) -> float:
        """计算关键点的可见性分数"""
        # 检查关键点是否在合理范围内
        valid_points = 0
        total_points = len(landmarks)
        
        for i, point in enumerate(landmarks):
            # 检查点是否在图像边界内
            if 0 <= point[0] <= 1920 and 0 <= point[1] <= 1080:  # 假设图像尺寸
                # 检查关键点是否符合手部解剖结构
                if self._is_anatomically_valid(landmarks, i):
                    valid_points += 1
        
        return valid_points / total_points
    
    def _is_anatomically_valid(self, landmarks: np.ndarray, point_idx: int) -> bool:
        """检查关键点是否符合手部解剖结构"""
        # 简单的解剖学约束检查
        # 这里可以添加更复杂的约束，比如指关节的角度限制等
        
        # 检查指尖是否在合理位置
        finger_tips = [4, 8, 12, 16, 20]  # 五个指尖的索引
        
        if point_idx in finger_tips:
            # 指尖应该远离手腕
            wrist = landmarks[0]
            tip = landmarks[point_idx]
            distance_to_wrist = np.linalg.norm(tip - wrist)
            
            # 合理的指尖到手腕距离范围
            if distance_to_wrist < 30 or distance_to_wrist > 200:
                return False
        
        return True
    
    def process_frame(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """处理单帧图像（增强版）"""
        self.frame_count += 1
        
        # 调用父类方法获取基础结果
        annotated_image, results = super().process_frame(image)
        
        if len(results['hands']) == 0:
            return annotated_image, results
        
        # 检测手部重合
        self.overlap_detected = self._detect_hand_overlap(results['hands'])
        
        # 如果检测到重合，应用增强处理
        if self.overlap_detected:
            # 处理遮挡
            results['hands'] = self._handle_occlusion(results['hands'])
            
            # 对每只手应用时间一致性
            for hand in results['hands']:
                hand_id = hand['id']
                stable_landmarks = self._apply_temporal_consistency(
                    hand['landmarks'], hand_id
                )
                hand['landmarks'] = stable_landmarks
                results['stable_landmarks'][hand_id] = stable_landmarks
            
            # 重新绘制稳定的结果
            annotated_image = image.copy()
            for hand in results['hands']:
                self._draw_stable_landmarks(
                    annotated_image, hand['landmarks'], hand['label']
                )
        
        # 添加状态信息
        self._draw_status_info(annotated_image, results)
        
        return annotated_image, results
    
    def _draw_status_info(self, image: np.ndarray, results: Dict):
        """绘制状态信息"""
        # 显示重合状态
        status_text = "OVERLAP DETECTED" if self.overlap_detected else "NORMAL"
        color = (0, 0, 255) if self.overlap_detected else (0, 255, 0)
        
        cv2.putText(image, status_text, (10, image.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 显示帧计数
        cv2.putText(image, f"Frame: {self.frame_count}", (10, image.shape[0] - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 显示检测到的手数
        cv2.putText(image, f"Hands: {len(results['hands'])}", (10, image.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    """主函数示例"""
    # 初始化高级稳定手部检测器
    detector = AdvancedStableHandDetector(
        confidence_threshold=0.7,
        smoothing_window=7,
        max_distance_threshold=25.0,
        velocity_threshold=15.0
    )
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    
    print("高级稳定手部检测器已启动")
    print("按 'q' 退出程序")
    print("按 'r' 重置检测器状态")
    print("按 's' 保存当前结果")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取帧")
            break
        
        frame_count += 1
        
        # 处理帧
        annotated_frame, results = detector.process_frame(frame)
        
        # 显示图像
        cv2.imshow('Advanced Stable Hand Detection', annotated_frame)
        
        # 处理按键
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector.reset()
            print("检测器状态已重置")
        elif key == ord('s'):
            # 保存结果
            save_path = f"stable_detection_frame_{frame_count}.jpg"
            cv2.imwrite(save_path, annotated_frame)
            print(f"结果已保存到: {save_path}")
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
