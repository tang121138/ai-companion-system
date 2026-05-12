from redis.commands.search.field import TextField,VectorField
from redis.commands.search.indexDefinition import IndexDefinition
from redis.commands.search.query import Query
import redis
import logging
import requests
import time
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def get_redis_conn(params):
    try:
        log_action("Get Redis Connection", "INFO", f"get redis connection with params: {params}")
        return redis.Redis(**params)
    except Exception as e:
        log_action("Get Redis Connection", "ERROR", f"get redis connection failed: {e}")
        return None

def log_action(action: str, status: str, message: str = ""):
    """通用日志记录函数"""
    log_entry = f"{action} - {status} - {message}"
    logger.info(log_entry)
    if status == "ERROR":
        logger.error(log_entry)
    elif status == "WARNING":
        logger.warning(log_entry)

def get_nomic_embedding(text, model_name="nomic-embed-text", base_url="http://localhost:11434"):

    url = f"{base_url}/api/embeddings"
    payload = {
        "model": model_name,
        "prompt": text,
        "options": {
            "temperature": 0.0  # 确保确定性输出
        }
    }
    
    try:
        log_action("Request Embedding", "INFO", f"request embedding for text: {text}")
        response = requests.post(url, json=payload)
        response.raise_for_status()
        return np.array(response.json()["embedding"],dtype=np.float32).tobytes()
 
    except Exception as e:
        log_action("Request Embedding", "ERROR", f"request embedding failed: {e}")
        return None

def create_vector_index(redis_conn:redis.Redis,index_name,schema,definition=None):
    try:
        if definition:
            log_action("Create Index", "INFO", f"create index {index_name} with definition: {definition}")
            redis_conn.ft(index_name).create_index(fields=schema, definition=definition)
            pass
        else:
            log_action("Create Index", "INFO", f"create index {index_name} with schema: {schema}")
            redis_conn.ft(index_name).create_index(fields=schema)
    except Exception as e:
        log_action("Create Index", "ERROR", f"create index failed: {e}")


def insert_vector(redis_conn:redis.Redis,index_name,mapping):

    try:
        key=f"{index_name}:{mapping["session_id"]}:{int(time.time())}"
        insert_mapping={
            "prompt":mapping["prompt"],
            "response":mapping["response"],
            "session_id":mapping["session_id"],
            "prompt_embedding":get_nomic_embedding(mapping["prompt"]),
            "response_embedding":get_nomic_embedding(mapping["response"])
        }
        redis_conn.hset(key,mapping=insert_mapping)
        redis_conn.expire(key,3600)
        log_action("Insert Vector", "INFO", f"insert vector for text: {mapping['prompt']} and {mapping['response']}")
    except Exception as e:
        log_action("Insert Vector", "ERROR", f"insert vector failed: {e}")

def hybrid_search(redis_conn: redis.Redis, index_name, query_vector, query_field, return_fields, text_query=None, k=5):
    base_query = f"*=>[KNN {k} @{query_field} $vec as score]"
    query_params = {"vec": query_vector}
    if text_query:
        base_query = f"({text_query})=>{base_query}"

    query = Query(base_query).sort_by("score").return_fields(*return_fields).paging(0, k).dialect(3)
    try:
        result = redis_conn.ft(index_name).search(
            query=query,
            query_params=query_params
        )
        log_action("Hybrid Search", "INFO", f"hybrid search result: {result}")
        return result
    except Exception as e:
        log_action("Hybrid Search", "ERROR", f"hybrid search failed: {e}")
        return None
    
def get_similar_text(query_result):
    similar_text=[]
    try:
        if query_result.total>0:
            for doc in query_result.docs:
                similar_text.append(doc.title)
        log_action("Get Similar Text", "INFO", f"get similar text: {similar_text}")
        return similar_text
    except Exception as e:
        log_action("Get Similar Text", "ERROR", f"get similar text failed: {e}")

def get_context_messages(redis_conn,index_name,session_id, current_prompt, max_context=3):
    try:
        # 生成当前问题的嵌入
        query_embedding = get_nomic_embedding(current_prompt)
        
        # 混合搜索：相同会话 + 相似问题
        result = hybrid_search(
            redis_conn=redis_conn,
            index_name=index_name,
            query_vector=query_embedding,
            query_field="prompt_embedding",
            return_fields=["prompt", "response"],
            text_query=f"@session_id:{session_id}",
            k=max_context*2  # 获取双倍结果供筛选
        )
        
        context = []
        if result and result.total > 0:
            # 按时间加权排序（简单实现）
            sorted_docs = sorted(result.docs, 
                               key=lambda x: float(x.id.split(":")[-1]),
                               reverse=True)[:max_context]
            for doc in sorted_docs:
                context.extend([
                    {"role": "user", "content": doc.prompt},
                    {"role": "assistant", "content": doc.response}
                ])
        return context
    except Exception as e:
        log_action("Get Context", "ERROR", f"get context faild: {e}")
        return []