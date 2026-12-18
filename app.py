from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import json
import base64
import torch
from openai import OpenAI
import time

# 解析单个caption字符串为字典形式
def parse_caption(caption_string):
    tags_dict = {}
    tags_list = caption_string.split(', ')
    for tag in tags_list:
        if ':' in tag:
            key, value = tag.split(': ', 1)
            tags_dict[key.strip().lower()] = value.strip()
    return tags_dict

# 设置路径
database_dir = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-metadata-master\image_url\总图片'
input_image_path = os.path.join(database_dir, 'B000FD03GI.jpg')  # 输入图片路径
text_description = 'same color dress with longer sleeves '  # 查询描述
clip_model_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion_clip'
save_dir = r'F:\学习资料\3.1\商务大数据分析实践'

# 构建数据库嵌入文件路径、图像路径文件路径和图片描述文件路径
database_embeddings_path = os.path.join(save_dir, 'new_embeddings.npy')
database_image_paths_path = os.path.join(save_dir, 'new_image_paths.json')
selected_descriptions_path = os.path.join(save_dir, 'selected_descriptions.json')

# 检查文件是否存在
if not all(os.path.exists(path) for path in [database_embeddings_path, database_image_paths_path, selected_descriptions_path]):
    print("一个或多个必需文件不存在，请检查路径。")
    exit()

# 加载数据库嵌入和图像路径，并清理无效路径
database_embeddings = np.load(database_embeddings_path)
with open(database_image_paths_path, 'r', encoding='utf-8') as f:
    database_image_paths = json.load(f)

# 清理无效路径，并相应调整嵌入向量
valid_paths = []
valid_embeddings = []
for path, embedding in zip(database_image_paths, database_embeddings):
    if os.path.exists(path):
        valid_paths.append(path)
        valid_embeddings.append(embedding)

database_embeddings = np.array(valid_embeddings)
database_image_paths = valid_paths

print(f"Loaded and validated {len(database_image_paths)} image paths.")
print(f"Loaded database embeddings with shape: {database_embeddings.shape}")

# 检查嵌入向量数量与图像路径数量是否一致
if database_embeddings.shape[0] != len(database_image_paths):
    print("嵌入向量数量与图像路径数量不一致，请检查数据。")
    exit()

# 检查输入图片是否在数据库中
if input_image_path in database_image_paths:
    input_index = database_image_paths.index(input_image_path)
else:
    input_index = None

# 加载CLIP模型和处理器
print("加载CLIP模型...")
processor = CLIPProcessor.from_pretrained(clip_model_path)
model = CLIPModel.from_pretrained(clip_model_path)

# 处理输入图像和文本描述
try:
    input_image = Image.open(input_image_path).convert('RGB')
    inputs_image = processor(images=input_image, return_tensors="pt", padding=True)
    inputs_text = processor(text=[text_description], return_tensors="pt", padding=True)

    with torch.no_grad():
        image_features = model.get_image_features(**inputs_image).numpy().squeeze()
        text_features = model.get_text_features(**inputs_text).numpy().squeeze()

except Exception as e:
    print(f"处理输入失败: {e}")
    exit()

# 组合查询嵌入
query_embedding = (image_features + text_features) / 2  # 简单平均

# 归一化查询嵌入
query_embedding_normalized = query_embedding / np.linalg.norm(query_embedding)

# 归一化数据库嵌入
database_embeddings_normalized = database_embeddings / np.linalg.norm(database_embeddings, axis=1, keepdims=True)

# 计算余弦相似度
similarities = np.dot(database_embeddings_normalized, query_embedding_normalized)

# 检索最相似的图片，排除输入图片
if input_index is not None:
    similarities[input_index] = -np.inf  # 排除自身

top_ten_indices = np.argsort(-similarities)[:10]

# 加载图片描述数据，并构建映射
with open(selected_descriptions_path, 'r', encoding='utf-8') as f:
    selected_descriptions = json.load(f)

image_id_to_description = {os.path.splitext(os.path.basename(item['target']))[0]: item['captions'] for item in selected_descriptions if 'target' in item and 'captions' in item}

# 获取最相似的图片路径和描述
top_ten_image_paths = [database_image_paths[idx] for idx in top_ten_indices]
top_ten_captions = [image_id_to_description.get(os.path.splitext(os.path.basename(path))[0], 'No description available') for path in top_ten_image_paths]

# 创建一个字典来存储图片路径及其对应的描述，方便后续处理
results = list(zip(top_ten_image_paths, top_ten_captions))

# 输出最相似的图片信息
print("\nTop ten most similar images:")
for i, (path, caption) in enumerate(results, start=1):
    print(f"{i}. 图片路径: {path}, 描述: {caption}")

# 创建带有时间戳的JSON文件
json_save_dir = os.path.join(save_dir, 'json')
os.makedirs(json_save_dir, exist_ok=True)
timestamp = time.strftime("%Y%m%d-%H%M%S")
json_filename = os.path.join(json_save_dir, f'top_similar_images_{timestamp}.json')

# 将最相似的图片编号（索引）保存到新的JSON文件中
top_ten_image_ids = [{"index": idx, "path": database_image_paths[idx]} for idx in top_ten_indices]
with open(json_filename, 'w', encoding='utf-8') as f:
    json.dump(top_ten_image_ids, f, ensure_ascii=False, indent=4)

print(f"\n已将最相似的图片编号保存到 {json_filename}")