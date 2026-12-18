import os
import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

# 设置图像文件夹和保存目录的路径
image_folder = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-metadata-master\image_url\总图片'  # 替换为实际路径
save_dir = r'F:\学习资料\3.1\商务大数据分析实践'  # 替换为实际路径

# 确保保存目录存在，如果不存在则创建
if not os.path.exists(save_dir):
    os.makedirs(save_dir, exist_ok=True)

# 加载Fashion CLIP模型
model_name = r'F:\学习资料\3.1\商务大数据分析实践\fashion_clip'  # 替换为实际路径
processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name).eval()

# 定义图像预处理步骤
preprocess = processor.image_processor

# 获取图像文件夹中的所有图片文件名
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

# 准备存储嵌入和图像路径的列表
embeddings = []
image_paths = []

# 遍历每张图片，进行预处理和特征提取
for img_file in image_files:
    img_path = os.path.join(image_folder, img_file)
    try:
        image = Image.open(img_path).convert('RGB')
        inputs = preprocess(images=image, return_tensors='pt')
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            embedding = outputs.squeeze().numpy()
        embeddings.append(embedding)
        image_paths.append(img_path)
        print(f'Processed {img_path}')
    except Exception as e:
        print(f'Failed to process {img_path}: {e}')

# 保存嵌入和图像路径
embeddings_array = np.array(embeddings)
np.save(os.path.join(save_dir, 'new_embeddings.npy'), embeddings_array)

with open(os.path.join(save_dir, 'new_image_paths.json'), 'w') as f:
    json.dump(image_paths, f)