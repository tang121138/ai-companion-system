from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn
import torch

# 创建 FastAPI 实例
app = FastAPI()

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

model = SentenceTransformer(
    "D:\\AI\\gre-multilingual-base",
    trust_remote_code=True,
    device=device,
)


# 定义请求体模型
class Texts(BaseModel):
    sentences: list


# 定义向量化的 API 路由
@app.post("/embedding")
async def encode_texts(texts: Texts):
    # 使用模型进行文本向量化
    embeddings = model.encode(texts.sentences)
    # 将嵌入转换为列表以便 JSON 序列化
    embeddings_list = embeddings.tolist()
    return {"embeddings": embeddings_list}

@app.post("/api/embeddings")
async def encode_texts(texts: Texts):
    # 使用模型进行文本向量化
    embeddings = model.encode(texts.sentences)
    # 将嵌入转换为列表以便 JSON 序列化
    embeddings_list = embeddings.tolist()
    return {"embeddings": embeddings_list}

# 运行应用
if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8899)
