import cv2
import os

# 定义图片文件夹路径和输出视频文件名
image_folder = 'masks_color'
video_name = 'output_video.mp4'

# 获取文件夹中的所有图片文件名，并按顺序排序
images = [img for img in os.listdir(image_folder) if img.endswith(".png") or img.endswith(".jpg")]
images.sort()

# 读取第一张图片以获取视频帧的宽度和高度
first_image_path = os.path.join(image_folder, images[0])
frame = cv2.imread(first_image_path)
height, width, layers = frame.shape

# 初始化视频写入对象
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(video_name, fourcc, 30, (width, height))

# 逐一读取每张图片并写入视频
for image in images:
    image_path = os.path.join(image_folder, image)
    frame = cv2.imread(image_path)
    video.write(frame)

# 释放视频写入对象
video.release()

print("视频合成完成，保存为", video_name)