import os
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 设置路径
fashion_clip_path = 'F:\\学习资料\\3.1\\商务大数据分析实践\\fashion_clip'
test_dresses_dir = 'F:\\学习资料\\3.1\\商务大数据分析实践\\fashion-iq-metadata-master\\image_url\\裙子测试'

# 加载模型和处理器
print("加载fashionclip模型...")
processor = CLIPProcessor.from_pretrained(fashion_clip_path)
model = CLIPModel.from_pretrained(fashion_clip_path)

# 定义候选标签
texture_labels = ["smooth texture", "rough texture", "patterned texture"]
fabric_labels = ["cotton fabric", "silk fabric", "denim fabric"]
shape_labels = ["A-line shape", "straight shape", "fit-and-flare shape"]
part_labels = ["high collar part", "sleeveless part", "puffed sleeve part"]
style_labels = ["minimalist style", "vintage style", "bohemian style"]

# 生成标签嵌入
def get_label_embeddings(labels):
    embeddings = []
    for label in labels:
        inputs = processor(text=label, return_tensors="pt")
        with torch.no_grad():
            embedding = model.get_text_features(**inputs)
            embeddings.append(embedding.numpy())
    return np.vstack(embeddings)

texture_embeddings = get_label_embeddings(texture_labels)
fabric_embeddings = get_label_embeddings(fabric_labels)
shape_embeddings = get_label_embeddings(shape_labels)
part_embeddings = get_label_embeddings(part_labels)
style_embeddings = get_label_embeddings(style_labels)

# 收集测试图片路径
def collect_image_paths(directory):
    image_extensions = ['.jpg', '.jpeg', '.png']
    image_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_paths.append(os.path.join(root, file))
    return image_paths

test_images = collect_image_paths(test_dresses_dir)

# 处理每张图片
for img_path in test_images:
    try:
        image = Image.open(img_path).convert('RGB')
        inputs_image = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            image_embedding = model.get_image_features(**inputs_image).numpy()
        
        # 计算相似度
        def get_top_label(image_emb, label_embeddings, labels):
            similarities = cosine_similarity(image_emb, label_embeddings)
            top_idx = np.argmax(similarities)
            return labels[top_idx]
        
        texture = get_top_label(image_embedding, texture_embeddings, texture_labels)
        fabric = get_top_label(image_embedding, fabric_embeddings, fabric_labels)
        shape = get_top_label(image_embedding, shape_embeddings, shape_labels)
        part = get_top_label(image_embedding, part_embeddings, part_labels)
        style = get_top_label(image_embedding, style_embeddings, style_labels)
        
        print(f"图片路径: {img_path}")
        print(f"Texture: {texture}")
        print(f"Fabric: {fabric}")
        print(f"Shape: {shape}")
        print(f"Part: {part}")
        print(f"Style: {style}")
        print("-" * 50)
    except Exception as e:
        print(f"处理图片 {img_path} 时出错: {e}")