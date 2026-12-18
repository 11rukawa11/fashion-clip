import os
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from tqdm import tqdm  # 导入tqdm

# 定义路径
image_dir = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-metadata-master\image_url\asin2url.dress'
train_json = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-master\captions\cap.dress.train.json'
val_json = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-master\captions\cap.dress.val.json'
embeddings_path = r'F:\学习资料\3.1\商务大数据分析实践\embeddings.npy'
image_paths_path = r'F:\学习资料\3.1\商务大数据分析实践\image_paths.json'
model_name_or_path = r'F:\学习资料\3.1\商务大数据分析实践\fashion_clip'

# 加载image_paths.json
with open(image_paths_path, 'r', encoding='utf-8') as f:
    image_paths = json.load(f)

# 加载dress_embeddings.npy
embeddings = np.load(embeddings_path)

# 加载训练集和验证集JSON文件
def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

train_data = load_json(train_json)
val_data = load_json(val_json)

# 创建图像路径到嵌入的映射
image_path_to_embedding = {path: embeddings[i] for i, path in enumerate(image_paths)}

# 准备训练数据
train_pairs = []
for entry in train_data:
    candidate = entry['candidate']
    captions = entry['captions']
    image_path = os.path.join(image_dir, f"{candidate}.jpg")
    if image_path in image_path_to_embedding:
        for caption in captions:
            train_pairs.append((image_path, caption))

# 准备验证数据
val_pairs = []
for entry in val_data:
    candidate = entry['candidate']
    captions = entry['captions']
    image_path = os.path.join(image_dir, f"{candidate}.jpg")
    if image_path in image_path_to_embedding:
        for caption in captions:
            val_pairs.append((image_path, caption))

# 定义图像变换（移除归一化）
image_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),  # 注意这里只转换为张量，不进行归一化
])

# 自定义数据集类
class ImageTextDataset(Dataset):
    def __init__(self, pairs, transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, caption = self.pairs[idx]
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            image = torch.zeros(3, 224, 224)  # 处理无法打开的图像
        return image, caption

# 创建数据加载器
train_dataset = ImageTextDataset(train_pairs, image_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)

val_dataset = ImageTextDataset(val_pairs, image_transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

# 加载CLIP模型和处理器
model = CLIPModel.from_pretrained(model_name_or_path)
processor = CLIPProcessor.from_pretrained(model_name_or_path)

# 定义损失函数和优化器
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-5)

# 将模型移动到GPU（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# 训练循环
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    
    # 使用tqdm创建进度条
    train_loader_tqdm = tqdm(train_loader, desc=f'Training Epoch [{epoch+1}/{num_epochs}]', unit='batch')
    
    for images, captions in train_loader_tqdm:
        images = images.to(device)
        inputs = processor(text=captions, images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = model(**inputs)
        logits = outputs.logits_per_image
        labels = torch.arange(len(images)).to(device)

        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        avg_loss = total_loss / (train_loader_tqdm.n + 1)
        train_loader_tqdm.set_postfix({'Loss': f'{avg_loss:.4f}'})  # 更新进度条信息

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')

    # 验证循环
    model.eval()
    val_loss = 0
    with torch.no_grad():
        val_loader_tqdm = tqdm(val_loader, desc=f'Validation Epoch [{epoch+1}/{num_epochs}]', unit='batch')
        for images, captions in val_loader_tqdm:
            images = images.to(device)
            inputs = processor(text=captions, images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            logits = outputs.logits_per_image
            labels = torch.arange(len(images)).to(device)

            loss = loss_fn(logits, labels)
            val_loss += loss.item()
            avg_val_loss = val_loss / (val_loader_tqdm.n + 1)
            val_loader_tqdm.set_postfix({'Val Loss': f'{avg_val_loss:.4f}'})  # 更新进度条信息
    
    print(f'Validation Loss: {avg_val_loss:.4f}')

# 保存微调后的模型
model_path = 'fine-tuned-clip-model.pth'
torch.save(model.state_dict(), model_path)
print(f'模型已保存至 {model_path}')

if __name__ == "__main__":
    pass  # 确保主程序逻辑被包含在这个保护块中