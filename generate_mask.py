import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import hydra
import mediapipe as mp

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

# 优化计算性能
if device.type == "cuda":
    # use bfloat16 for the entire notebook
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    autocast.__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# 加载模型
from sam2.build_sam import build_sam2_video_predictor

# 初始化 Hydra 并设置配置路径
hydra.core.global_hydra.GlobalHydra.instance().clear()
hydra.initialize(config_path="../sam2/sam2_configs")

sam2_checkpoint = '/root/sam2/checkpoints/sam2.1_hiera_large.pt'
sam2_config = 'sam2.1_hiera_l.yaml'

predictor = build_sam2_video_predictor(sam2_config, sam2_checkpoint, device)

# 为图片添加掩码
def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])])
    else:
        cmap = plt.get_cmap("tab10")
        cmap_index = 0 if obj_id is None else obj_id
        color = np.array([*cmap(cmap_index)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

# 可视化点击
def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)

# 可视化框选
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2]-box[0], box[3]-box[1]
    ax.add_patch(plt.Rectangle((x0,y0),w,h,edgecolor='green', facecolor=(0,0,0,0), lw=2))

# 选择要处理的视频
video_dir='/root/sam2/videos/out'

frame_names = [p for p in os.listdir(video_dir) if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]]
frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

# 显示一帧
frame_idx = 50
plt.figure(figsize=(9,6))
plt.title(f"Frame:{frame_idx}")
plt.imshow(Image.open(os.path.join(video_dir, frame_names[frame_idx])))
frame_image = Image.open(os.path.join(video_dir, frame_names[frame_idx]))

# 计算手部关键点的中心点
def calculate_center_point(landmarks):
    x_coords = [landmark.x for landmark in landmarks]
    y_coords = [landmark.y for landmark in landmarks]
    center_x = np.mean(x_coords) * np.array(frame_image.shape[1])
    center_y = np.mean(y_coords) * np.array(frame_image.shape[0])
    return np.array([center_x, center_y], dtype=np.float32)


# 初始化推理状态
inference_state = predictor.init_state(video_path=video_dir)

# 格式化推理状态
predictor.reset_state(inference_state)

# 使用点击交互
ann_frame_idx = 50  # the frame index we interact with
ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)

points = {}; labels={}
# Let's add a positive click at (x, y) = (210, 350) to get started
points[0] = np.array([[210, 350]], dtype=np.float32)
# for labels, `1` means positive click and `0` means negative click
labels[0] = np.array([1], np.int32)
_, out_obj_ids, out_mask_logits = predictor.add_new_points(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,
    obj_id=ann_obj_id,
    points=points[0],
    labels=labels[0],
)

# 初始化第二个物体的点击点和标签
points[1] = np.array([[600, 600]], dtype=np.float32)
labels[1] = np.array([1], np.int32)
ann_obj_id2 = 2  # 给第二个物体一个唯一的ID

# 添加第二个物体的点击点
_, out_obj_ids, out_mask_logits = predictor.add_new_points(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,
    obj_id=ann_obj_id2,
    points=points[1],
    labels=labels[1],
)



# 显示结果
plt.figure(figsize=(9, 6))
plt.title(f"frame {ann_frame_idx}")
plt.imshow(Image.open(os.path.join(video_dir, frame_names[ann_frame_idx])))

for i, out_obj_id in enumerate(out_obj_ids):
    show_points(points[i], labels[i], plt.gca())
    show_mask((out_mask_logits[i] > 0.0).cpu().numpy(), plt.gca(), obj_id=out_obj_id)

# 保存mask
mask_dir = '/root/sam2/masks'
os.makedirs(mask_dir, exist_ok=True)

# 进行传播
video_segments = {}
for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
    video_segments[out_frame_idx] = {
        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }
    for obj_id, mask in video_segments[out_frame_idx].items():
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        mask_image = Image.fromarray((mask * 255).astype(np.uint8))
        mask_image.save(os.path.join(mask_dir, f"frame_{out_frame_idx}_obj_{obj_id}.png"))