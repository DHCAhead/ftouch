import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import math
from typing import List, Dict, Optional, Tuple

class StableHandDetector:
    """
    稳定的手部关键点检测器
    使用多种策略来减少手部重合时的跳变和抖动
    包含重合检测、时间平滑、异常值过滤等功能
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.7,
                 smoothing_window: int = 5,
                 max_distance_threshold: float = 50.0,
                 velocity_threshold: float = 30.0,
                 overlap_threshold: float = 80.0):
        """
        初始化稳定手部检测器
        
        Args:
            confidence_threshold: 检测置信度阈值
            smoothing_window: 平滑窗口大小
            max_distance_threshold: 最大距离阈值（像素）
            velocity_threshold: 速度阈值（像素/帧）
            overlap_threshold: 手部重合判断阈值（像素）
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=confidence_threshold,
            min_tracking_confidence=confidence_threshold
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 参数设置
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window
        self.max_distance_threshold = max_distance_threshold
        self.velocity_threshold = velocity_threshold
        self.overlap_threshold = overlap_threshold
        
        # 历史数据存储
        self.landmark_history = {}  # 存储每只手的历史关键点
        self.confidence_history = {}  # 存储置信度历史
        self.velocity_history = {}  # 存储速度历史
        
        # 平滑滤波器
        self.smoothed_landmarks = {}
        
        # 状态跟踪
        self.hand_ids = {}  # 手部ID分配
        self.next_hand_id = 0
        self.overlap_detected = False
        self.frame_count = 0
        
    def _calculate_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """计算两点之间的距离"""
        return np.linalg.norm(p1 - p2)
    
    def _calculate_velocity(self, landmarks_current: np.ndarray, 
                          landmarks_previous: np.ndarray) -> float:
        """计算关键点的平均速度"""
        if landmarks_previous is None:
            return 0.0
        
        velocities = []
        for i in range(len(landmarks_current)):
            vel = self._calculate_distance(landmarks_current[i], landmarks_previous[i])
            velocities.append(vel)
        
        return np.mean(velocities)
    
    def _detect_outliers(self, landmarks: np.ndarray, 
                        history: deque) -> List[int]:
        """检测异常关键点"""
        if len(history) < 2:
            return []
        
        outliers = []
        recent_landmarks = np.array(list(history))
        
        for i in range(len(landmarks)):
            # 计算当前点与历史点的平均距离
            distances = []
            for hist_landmarks in recent_landmarks:
                dist = self._calculate_distance(landmarks[i], hist_landmarks[i])
                distances.append(dist)
            
            avg_distance = np.mean(distances)
            
            # 如果距离超过阈值，标记为异常点
            if avg_distance > self.max_distance_threshold:
                outliers.append(i)
        
        return outliers
    
    def _smooth_landmarks(self, landmarks: np.ndarray, 
                         hand_id: str) -> np.ndarray:
        """使用滑动平均平滑关键点"""
        if hand_id not in self.landmark_history:
            self.landmark_history[hand_id] = deque(maxlen=self.smoothing_window)
        
        history = self.landmark_history[hand_id]
        
        # 如果历史数据不足，直接返回当前关键点
        if len(history) == 0:
            history.append(landmarks.copy())
            return landmarks
        
        # 检测异常点
        outliers = self._detect_outliers(landmarks, history)
        
        # 计算速度
        velocity = self._calculate_velocity(landmarks, history[-1])
        
        # 如果速度过快或存在异常点，使用稳定化策略
        if velocity > self.velocity_threshold or len(outliers) > 5:
            # 策略1: 使用历史数据的加权平均
            if len(history) >= 3:
                weights = np.linspace(0.1, 1.0, len(history))
                weights = weights / np.sum(weights)
                
                smoothed = np.zeros_like(landmarks)
                for i, hist_landmarks in enumerate(history):
                    smoothed += weights[i] * hist_landmarks
                
                # 策略2: 对于异常点，使用相邻稳定点插值
                for outlier_idx in outliers:
                    smoothed[outlier_idx] = self._interpolate_landmark(
                        landmarks, outlier_idx, history[-1]
                    )
                
                landmarks = smoothed
        
        # 更新历史记录
        history.append(landmarks.copy())
        
        return landmarks
    
    def _interpolate_landmark(self, landmarks: np.ndarray, 
                            outlier_idx: int, 
                            previous_landmarks: np.ndarray) -> np.ndarray:
        """使用相邻稳定点插值异常点"""
        # 获取手部拓扑结构
        connections = self._get_hand_connections()
        
        # 找到与异常点相连的稳定点
        connected_points = []
        for connection in connections:
            if outlier_idx in connection:
                other_idx = connection[0] if connection[1] == outlier_idx else connection[1]
                # 检查相连点是否稳定
                if self._calculate_distance(landmarks[other_idx], 
                                          previous_landmarks[other_idx]) < self.max_distance_threshold:
                    connected_points.append(other_idx)
        
        if len(connected_points) == 0:
            # 如果没有稳定的相连点，使用历史位置
            return previous_landmarks[outlier_idx]
        
        # 使用相连稳定点的加权平均进行插值
        interpolated = np.zeros(2)
        weights = []
        
        for connected_idx in connected_points:
            # 根据历史稳定性计算权重
            weight = 1.0 / (1.0 + self._calculate_distance(
                landmarks[connected_idx], previous_landmarks[connected_idx]
            ))
            weights.append(weight)
            
            # 使用骨骼比例进行插值
            relative_pos = previous_landmarks[outlier_idx] - previous_landmarks[connected_idx]
            interpolated += weight * (landmarks[connected_idx] + relative_pos)
        
        weights = np.array(weights)
        interpolated = interpolated / np.sum(weights)
        
        return interpolated
    
    def _get_hand_connections(self) -> List[Tuple[int, int]]:
        """获取手部关键点连接关系"""
        return [
            # 拇指
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 食指
            (0, 5), (5, 6), (6, 7), (7, 8),
            # 中指
            (0, 9), (9, 10), (10, 11), (11, 12),
            # 无名指
            (0, 13), (13, 14), (14, 15), (15, 16),
            # 小指
            (0, 17), (17, 18), (18, 19), (19, 20)
        ]
    
    def _assign_hand_id(self, landmarks: np.ndarray, 
                       handedness: str) -> str:
        """为检测到的手分配稳定的ID"""
        hand_key = f"{handedness}"
        
        # 如果是新检测到的手，分配新ID
        if hand_key not in self.hand_ids:
            self.hand_ids[hand_key] = f"hand_{self.next_hand_id}"
            self.next_hand_id += 1
        
        return self.hand_ids[hand_key]
    
    def _calculate_hand_confidence(self, landmarks: np.ndarray, 
                                 hand_id: str) -> float:
        """计算手部检测的整体置信度"""
        if hand_id not in self.landmark_history:
            return 0.5
        
        history = self.landmark_history[hand_id]
        if len(history) < 2:
            return 0.5
        
        # 基于稳定性计算置信度
        stability_scores = []
        for i in range(min(3, len(history))):
            if i > 0:
                stability = 1.0 / (1.0 + self._calculate_velocity(
                    history[-1], history[-1-i]
                ))
                stability_scores.append(stability)
        
        if len(stability_scores) == 0:
            return 0.5
        
        return np.mean(stability_scores)
    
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
    
    def _apply_overlap_stabilization(self, hands_data: List[Dict]) -> List[Dict]:
        """当检测到重合时应用稳定化策略"""
        for hand in hands_data:
            hand_id = hand['id']
            current_landmarks = hand['landmarks']
            
            # 获取历史数据
            if hand_id in self.landmark_history and len(self.landmark_history[hand_id]) > 2:
                history = list(self.landmark_history[hand_id])
                
                # 使用更强的时间平滑
                weights = np.array([0.1, 0.2, 0.7])  # 更依赖历史数据
                if len(history) >= 3:
                    smoothed = np.zeros_like(current_landmarks)
                    for i, hist_landmarks in enumerate(history[-3:]):
                        smoothed += weights[i] * hist_landmarks
                    
                    # 与当前检测结果融合，重合时更保守
                    alpha = 0.8  # 更依赖历史平滑结果
                    final_landmarks = alpha * smoothed + (1 - alpha) * current_landmarks
                    hand['landmarks'] = final_landmarks
                    hand['confidence'] *= 0.9  # 降低置信度表示不确定性
        
        return hands_data
    
    def process_frame(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        处理单帧图像，返回稳定的手部关键点
        
        Args:
            image: 输入图像
            
        Returns:
            annotated_image: 标注后的图像
            results: 处理结果字典
        """
        self.frame_count += 1
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        annotated_image = image.copy()
        hand_results = {
            'hands': [],
            'stable_landmarks': {},
            'confidence_scores': {},
            'overlap_detected': False
        }
        
        if results.multi_hand_landmarks:
            for idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                # 提取关键点坐标
                landmarks = np.array([
                    [lm.x * image.shape[1], lm.y * image.shape[0]]
                    for lm in hand_landmarks.landmark
                ])
                
                # 分配手部ID
                hand_label = handedness.classification[0].label
                hand_id = self._assign_hand_id(landmarks, hand_label)
                
                # 应用稳定化处理
                stable_landmarks = self._smooth_landmarks(landmarks, hand_id)
                
                # 计算置信度
                confidence = self._calculate_hand_confidence(stable_landmarks, hand_id)
                
                # 存储结果
                hand_results['hands'].append({
                    'id': hand_id,
                    'label': hand_label,
                    'landmarks': stable_landmarks,
                    'confidence': confidence
                })
            
            # 检测手部重合
            self.overlap_detected = self._detect_hand_overlap(hand_results['hands'])
            hand_results['overlap_detected'] = self.overlap_detected
            
            # 如果检测到重合，应用额外的稳定化策略
            if self.overlap_detected:
                hand_results['hands'] = self._apply_overlap_stabilization(hand_results['hands'])
            
            # 更新结果字典
            for hand in hand_results['hands']:
                hand_id = hand['id']
                hand_results['stable_landmarks'][hand_id] = hand['landmarks']
                hand_results['confidence_scores'][hand_id] = hand['confidence']
                
                # 绘制稳定的关键点
                self._draw_stable_landmarks(annotated_image, hand['landmarks'], hand['label'])
        
        # 绘制状态信息
        self._draw_status_info(annotated_image, hand_results)
        
        return annotated_image, hand_results
    
    def _draw_stable_landmarks(self, image: np.ndarray, 
                             landmarks: np.ndarray, 
                             hand_label: str):
        """绘制稳定的手部关键点"""
        # 绘制关键点
        color = (0, 255, 0) if not self.overlap_detected else (0, 255, 255)  # 重合时用黄色
        for i, (x, y) in enumerate(landmarks):
            cv2.circle(image, (int(x), int(y)), 5, color, -1)
            cv2.putText(image, str(i), (int(x), int(y-10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        # 绘制连接线
        connections = self._get_hand_connections()
        line_color = (255, 0, 0) if not self.overlap_detected else (0, 165, 255)  # 重合时用橙色
        for connection in connections:
            start_idx, end_idx = connection
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start_point = tuple(landmarks[start_idx].astype(int))
                end_point = tuple(landmarks[end_idx].astype(int))
                cv2.line(image, start_point, end_point, line_color, 2)
        
        # 显示手部标签
        if len(landmarks) > 0:
            wrist = landmarks[0]
            label_color = (0, 255, 255) if not self.overlap_detected else (0, 0, 255)
            cv2.putText(image, f"{hand_label}", 
                       (int(wrist[0]), int(wrist[1] - 20)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)
    
    def _draw_status_info(self, image: np.ndarray, results: Dict):
        """绘制状态信息"""
        # 显示重合状态
        if results['overlap_detected']:
            status_text = "OVERLAP DETECTED - STABILIZING"
            color = (0, 0, 255)  # 红色
        else:
            status_text = "NORMAL TRACKING"
            color = (0, 255, 0)  # 绿色
        
        cv2.putText(image, status_text, (10, image.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # 显示帧计数和手数
        cv2.putText(image, f"Frame: {self.frame_count} | Hands: {len(results['hands'])}", 
                   (10, image.shape[0] - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def reset(self):
        """重置检测器状态"""
        self.landmark_history.clear()
        self.confidence_history.clear()
        self.velocity_history.clear()
        self.smoothed_landmarks.clear()
        self.hand_ids.clear()
        self.next_hand_id = 0
        self.overlap_detected = False
        self.frame_count = 0


def main():
    """主函数示例"""
    # 初始化稳定手部检测器
    detector = StableHandDetector(
        confidence_threshold=0.7,
        smoothing_window=5,
        max_distance_threshold=30.0,
        velocity_threshold=20.0,
        overlap_threshold=60.0  # 重合检测阈值
    )
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    
    print("🚀 稳定手部检测器已启动")
    print("📋 功能说明:")
    print("   - 自动检测手部重合并应用稳定化")
    print("   - 实时显示检测状态")
    print("   - 颜色变化表示重合状态")
    print("⌨️  按键说明:")
    print("   - 'q': 退出程序")
    print("   - 'r': 重置检测器状态")
    print("   - 's': 保存当前帧")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取帧")
            break
        
        frame_count += 1
        
        # 处理帧
        annotated_frame, results = detector.process_frame(frame)
        
        # 显示结果信息
        y_offset = 30
        for hand_info in results['hands']:
            confidence_color = (0, 255, 0) if hand_info['confidence'] > 0.7 else (0, 255, 255)
            text = f"{hand_info['label']}: {hand_info['confidence']:.2f}"
            cv2.putText(annotated_frame, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, confidence_color, 2)
            y_offset += 30
        
        # 显示图像
        cv2.imshow('Stable Hand Detection - 稳定手部检测', annotated_frame)
        
        # 处理按键
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector.reset()
            print("✅ 检测器状态已重置")
        elif key == ord('s'):
            save_path = f"stable_detection_frame_{frame_count}.jpg"
            cv2.imwrite(save_path, annotated_frame)
            print(f"💾 帧已保存到: {save_path}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("👋 程序已退出")


if __name__ == "__main__":
    main()
