# 初始化OpenAI客户端
client = OpenAI(
    api_key="sk-ff2889fd7e1f46f98ae2b56d8f4999ff",  # 请替换为你的API密钥
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 创建带有图像和详细文本指令的消息体
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            },
            {
                "type": "text",
                "text": (
                    "基于提供的图像和描述 ('%s'), 请生成这件服装的详细英文描述。"
                    "包括颜色、质地、面料、形状、部件和风格的细节。"
                ) % text_description
            }
        ]
    }
]

# 发送请求给API以获取生成的详细描述
try:
    completion = client.chat.completions.create(
        model="qwen-vl-max-latest",
        messages=messages
    )
    generated_description = completion.choices[0].message.content
    print("生成的详细描述:")
    print(generated_description)
except Exception as e:
    print(f"API调用发生错误: {e}")
    exit()

# 读取 top_ten_captions
# 假设 top_ten_image_paths 已经通过之前的代码获取
# 这里需要确保 top_ten_image_paths 和 top_ten_captions 是对应的
# 由于原始代码中没有提供 top_ten_image_paths 的生成逻辑，这里假设已经获取

# 获取 top_ten_captions
top_ten_captions = [image_path_to_description.get(path, '') for path in top_ten_image_paths]

# 使用 TF-IDF 进行文本相似度比较
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform([generated_description] + top_ten_captions)

# 计算余弦相似度
cosine_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

# 获取最高相似度的索引
top_match_index = cosine_similarities.argmax()
highest_similarity = cosine_similarities[top_match_index]
selected_caption = top_ten_captions[top_match_index]
selected_image_path = top_ten_image_paths[top_match_index]

# 输出结果
print("\n最匹配的描述:")
print(f"图片路径: {selected_image_path}")
print(f"原始描述 (Caption): {selected_caption}")
print(f"生成的描述: {generated_description}")
print(f"相似度分数: {highest_similarity:.4f}")