# Fashion Image Retrieval (CLIP + LLM)

Semantic fashion image retrieval combining **CLIP embeddings** with a **large language model** for query understanding — retrieve clothing images from natural-language descriptions.

## Pipeline

1. **Fine-tune** a CLIP model on fashion images (`微调.py`)
2. **Generate** text descriptions of clothing with an LLM (`生成描述.py`)
3. **Embed** images and text into a shared vector space (`嵌入.py`)
4. **Retrieve** the best-matching images for a text query (`app.py`, `测试.py`)

## Code Files

| File | Purpose |
|------|---------|
| `app.py` | Main application (query → retrieve) |
| `微调.py` | CLIP fine-tuning |
| `嵌入.py` | Image / text embedding |
| `生成描述.py` | LLM-based description generation |
| `测试.py` | Retrieval evaluation |
| `print_labels.py` | Label printing utility |

## Note

Trained model weights and embeddings (`*.pth`, `*.safetensors`, `*.npy`, ~600 MB each) are excluded from this repository — see `.gitignore`. This repo contains the source code only.
