import os
import json
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import torch.nn.functional as F

# 指定路径
model_name_or_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion_clip'
model_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion_clip\fine-tuned-clip-model.pth'
image_dir = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-metadata-master\image_url\asin2url.dress'
test_json_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-master\captions\cap.dress.test.json'
split_test_json_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-master\image_splits\split.dress.test.json'

# 定义device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 检查模型文件是否存在
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}")

# 加载CLIP模型和处理器，并将模型移动到device
model = CLIPModel.from_pretrained(model_name_or_path).to(device)
processor = CLIPProcessor.from_pretrained(model_name_or_path)

# 加载微调后的模型参数，并设置strict=False以提高兼容性
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model.eval()

# 加载测试集分割文件
with open(split_test_json_path, 'r', encoding='utf-8') as f:
    test_candidates = json.load(f)
test_candidates_set = set(test_candidates)

# 加载测试集JSON文件并过滤
with open(test_json_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 整理数据
images_list = []
captions_list = []
caption_to_image_indices = []
image_to_index = {}

for entry in test_data:
    candidate = entry['candidate']
    if candidate in test_candidates_set:
        image_path = os.path.join(image_dir, f"{candidate}.jpg")
        if os.path.exists(image_path):
            if image_path not in image_to_index:
                image_to_index[image_path] = len(images_list)
                images_list.append(image_path)
            image_index = image_to_index[image_path]
            for caption in entry['captions']:
                captions_list.append(caption)
                caption_to_image_indices.append(image_index)

# 加载图像嵌入向量
def encode_images(images_list, processor, model, device):
    image_features_list = []
    for image_path in tqdm(images_list, desc="Encoding images"):
        try:
            image = Image.open(image_path).convert('RGB')
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                vision_outputs = model.vision_model(**inputs)
                image_features = vision_outputs.pooler_output
                # Apply visual projection
                image_features = model.visual_projection(image_features)
                image_features = image_features.squeeze(0).cpu()
                image_features_list.append(image_features)
        except Exception as e:
            print(f"Error encoding image {image_path}: {e}")
    image_features = torch.stack(image_features_list, dim=0)
    return image_features

# 加载描述嵌入向量
def encode_texts(captions_list, processor, model, device):
    text_features_list = []
    batch_size = 64
    for i in tqdm(range(0, len(captions_list), batch_size), desc="Encoding texts"):
        batch_captions = captions_list[i:i+batch_size]
        inputs = processor(text=batch_captions, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            text_outputs = model.text_model(**inputs)
            text_features = text_outputs.pooler_output
            # Apply text projection
            text_features = model.text_projection(text_features)
            text_features = text_features.cpu()
            text_features_list.append(text_features)
    text_features = torch.cat(text_features_list, dim=0)
    return text_features

# 计算相似度矩阵
image_features = encode_images(images_list, processor, model, device)
text_features = encode_texts(captions_list, processor, model, device)

# 特征归一化
image_features = F.normalize(image_features, p=2, dim=1)
text_features = F.normalize(text_features, p=2, dim=1)

similarity_matrix = image_features @ text_features.T

# 计算评估指标
def compute_metrics(similarity_matrix, caption_to_image_indices, k=1):
    num_images = similarity_matrix.shape[0]
    num_captions = similarity_matrix.shape[1]
    
    captions_per_image = {}
    for caption_idx, image_idx in enumerate(caption_to_image_indices):
        if image_idx not in captions_per_image:
            captions_per_image[image_idx] = []
        captions_per_image[image_idx].append(caption_idx)
    
    recall_at_k = 0
    average_precision = 0
    
    for image_idx in range(num_images):
        scores = similarity_matrix[image_idx, :]
        sorted_indices = torch.argsort(scores, descending=True)
        top_k_indices = sorted_indices[:k]
        correct_captions = captions_per_image.get(image_idx, [])
        
        if any(idx in correct_captions for idx in top_k_indices):
            recall_at_k += 1
        
        num_correct = 0
        precision_sum = 0
        for rank, caption_idx in enumerate(sorted_indices):
            if caption_idx in correct_captions:
                num_correct += 1
                precision = num_correct / (rank + 1)
                precision_sum += precision
        if num_correct > 0:
            average_precision += precision_sum / num_correct
    
    recall_at_k /= num_images
    average_precision /= num_images
    return recall_at_k, average_precision

# 计算不同k值的评估指标
recall_at_1, mAP_at_1 = compute_metrics(similarity_matrix, caption_to_image_indices, k=1)
recall_at_5, mAP_at_5 = compute_metrics(similarity_matrix, caption_to_image_indices, k=5)

print(f"Recall@1: {recall_at_1:.4f}")
print(f"mAP@1: {mAP_at_1:.4f}")
print(f"Recall@5: {recall_at_5:.4f}")
print(f"mAP@5: {mAP_at_5:.4f}")