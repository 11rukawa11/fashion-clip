from openai import OpenAI
import os
import base64
import json

# 初始化OpenAI客户端
client = OpenAI(
    api_key="sk-ff2889fd7e1f46f98ae2b56d8f4999ff",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def encode_image(image_path):
    """Encode image to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def get_image_tags(base64_image):
    """Call the API to get tags for a single image encoded in base64."""
    completion = client.chat.completions.create(
        model="qwen-vl-max-latest",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                    },
                    {"type": "text", "text": "Generate English tags for color, texture, fabric, shape, part, and style."}
                ]
            }
        ]
    )
    return completion.choices[0].message.content

def process_images(directory, output_json):
    """Process all images in the given directory and save tags to a JSON file."""
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp'))]
    results = []

    for image_file in image_files:
        image_path = os.path.join(directory, image_file)
        try:
            base64_image = encode_image(image_path)
            tags = get_image_tags(base64_image)
            results.append({
                'filename': image_file,
                'tags': tags
            })
        except Exception as e:
            print(f"Failed to process {image_file}: {e}")

    # Save the results to a JSON file
    with open(output_json, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    image_directory = r'F:\学习资料\3.1\商务大数据分析实践\fashion-iq-metadata-master\image_url\总图片'
    output_json_path = os.path.join(os.path.dirname(image_directory), 'image_tags.json')
    
    # Process the images and save the tags
    process_images(image_directory, output_json_path)