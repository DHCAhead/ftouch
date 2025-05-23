import cv2
import numpy as np
from enum import Enum
from scipy import ndimage

class GestureState(Enum):
    IDLE = 0
    START = 1  
    TOUCH = 2
    END = 3

class GestureDetector:
    def __init__(self):
        self.state = GestureState.IDLE
        self.stable_frames = 0
        self.touch_duration = 0
        self.min_stable_frames = 5      # 增加稳定帧数要求
        self.max_touch_duration = 30    # 触摸状态最大持续时间
        self.touch_history = []
        self.max_history = 10           # 缩短历史记录长度
        
        # 优化后的参数配置
        self.distance_threshold = {
            'min': 5,  
            'max': 30000  
        }
        self.motion_threshold = 1.5     # 降低运动阈值
        self.area_threshold = 50        # 新增接触面积阈值
        self.speed_threshold = 3.0      # 分离速度阈值

    def calculate_centroid(self, mask):
        """计算掩码质心"""
        if np.sum(mask) == 0:
            return None
        return np.array(ndimage.center_of_mass(mask))

    def calculate_iou(self, mask1, mask2):
        """计算IoU（保留备用）"""
        intersection = np.logical_and(mask1, mask2)
        union = np.logical_or(mask1, mask2)
        union_sum = np.sum(union)
        return np.sum(intersection) / union_sum if union_sum > 0 else 0.0
    
    def is_stationary(self, masks):
        """改进的静止检测：计算连续帧间平均运动量"""
        if len(masks) < 5:
            return False
        motions = [np.mean(np.abs(masks[i] - masks[i-1])) for i in range(1, len(masks))]
        return np.mean(motions) < self.motion_threshold
    
    def check_distance(self, mask1, mask2):
        """检查有效距离"""
        c1 = self.calculate_centroid(mask1)
        c2 = self.calculate_centroid(mask2)
        if c1 is None or c2 is None:
            return False
        dist = np.linalg.norm(c1 - c2)
        return self.distance_threshold['min'] <= dist <= self.distance_threshold['max']
    
    def update(self, left_masks, right_masks):
        """状态机主逻辑"""
        # 基础检查
        if not left_masks or not right_masks:
            self._reset_state()
            return False, None
            
        current_left = left_masks[-1]
        current_right = right_masks[-1]
        
        if not self.check_distance(current_left, current_right):
            self._reset_state()
            return False, None
    
        result = False
        touch_point = None
        
        # 状态转移逻辑
        if self.state == GestureState.IDLE:
            if self._check_start(left_masks, right_masks):
                self.state = GestureState.START
                self.stable_frames = 0
                
        elif self.state == GestureState.START:
            if self._check_touch(current_left, current_right):
                self.stable_frames += 1
                if self.stable_frames >= self.min_stable_frames:
                    self.state = GestureState.TOUCH
                    self.touch_duration = 0
            else:
                self.stable_frames = max(0, self.stable_frames-1)
                
        elif self.state == GestureState.TOUCH:
            result = True
            touch_point = self._get_touch_point(current_left, current_right)
            self.touch_duration += 1
            
            # 超时或满足结束条件
            if self.touch_duration > self.max_touch_duration or self._check_end(left_masks, right_masks):
                self.state = GestureState.END
                
        elif self.state == GestureState.END:
            self._reset_state()
            
        # 更新触摸历史
        if result and touch_point is not None:
            self._update_touch_history(touch_point)
            return True, self._get_smoothed_point()
            
        return result, None

    def _reset_state(self):
        """重置状态"""
        self.state = GestureState.IDLE
        self.stable_frames = 0
        self.touch_duration = 0
        self.touch_history = []

    def _check_start(self, left_masks, right_masks):
        """改进的起始检测：使用向量方向判断"""
        if len(left_masks) < 5 or len(right_masks) < 5:
            return False
            
        # 计算运动向量
        left_start = self.calculate_centroid(left_masks[0])
        left_end = self.calculate_centroid(left_masks[-1])
        right_start = self.calculate_centroid(right_masks[0])
        right_end = self.calculate_centroid(right_masks[-1])
        
        if None in (left_start, left_end, right_start, right_end):
            return False
            
        approaching_vector = right_end - left_end
        movement_vector = right_end - right_start
        
        # 向量点积判断同向运动
        return np.dot(approaching_vector, movement_vector) > 0
        
    def _check_touch(self, left_mask, right_mask):
        """改用接触面积检测"""
        intersection = np.logical_and(left_mask, right_mask)
        return np.sum(intersection) > self.area_threshold
        
    def _check_end(self, left_masks, right_masks):
        """改进的结束检测：速度阈值"""
        if len(right_masks) < 5:
            return False
            
        right_start = self.calculate_centroid(right_masks[0])
        right_end = self.calculate_centroid(right_masks[-1])
        
        if None in (right_start, right_end):
            return False
            
        movement = np.linalg.norm(right_end - right_start)
        frames = len(right_masks)
        speed = movement / frames if frames > 0 else 0
        return speed > self.speed_threshold
        
    def _get_touch_point(self, left_mask, right_mask):
        """优先使用接触区域中心"""
        intersection = np.logical_and(left_mask, right_mask)
        if np.sum(intersection) > 0:
            point = ndimage.center_of_mass(intersection)
        else:  # 回退到质心平均
            left_center = self.calculate_centroid(left_mask)
            right_center = self.calculate_centroid(right_mask)
            point = (left_center + right_center) / 2
        return np.array(point)
    
    def _update_touch_history(self, point):
        """维护触摸点历史记录"""
        self.touch_history.append(point)
        if len(self.touch_history) > self.max_history:
            self.touch_history.pop(0)
            
    def _get_smoothed_point(self):
        """返回平滑后的触摸点"""
        if not self.touch_history:
            return None
        return np.mean(self.touch_history, axis=0)