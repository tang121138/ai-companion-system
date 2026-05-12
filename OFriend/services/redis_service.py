import redis
from config import Config
from utils import logger
import time
from redis.commands.search.query import Query
import numpy as np

class RedisService:
    def __init__(self):
        self.redis_params=Config().params["redis"]
        self.redis_index_params=Config().params["indices"]
        self.redis = redis.Redis(**self.redis_params)
        pass
    def create_vector_index(self,schema,definition=None):
        try:
            if definition:
                logger.log_action("RedisService.create_vector_index", "INFO", f"create index {self.redis_index_params["index_name"]} with definition: {definition}")
                self.redis.ft(self.redis_index_params["index_name"]).create_index(fields=schema, definition=definition)
            else:
                logger.log_action("RedisService.create_vector_index", "INFO", f"create index {self.redis_index_params["index_name"]} with schema: {schema}")
                self.redis.ft(self.redis_index_params["index_name"]).create_index(fields=schema)
        except Exception as e:
            logger.log_action("RedisService.create_vector_index", "ERROR", f"create index failed: {e}")

    def insert_vector(self,mapping):
        try:
            session_id = mapping["session_id"]
            # 统一转为小写，确保与TagField默认行为一致
            session_id_lower = session_id.lower()
            key=f"{self.redis_index_params["index_name"]}:{session_id_lower}:{int(time.time())}"
            insert_mapping={
                "prompt":mapping["prompt"],
                "response":mapping["response"],
                "session_id":mapping["session_id"],
                "prompt_embedding": mapping["prompt_embedding"],
                "response_embedding": mapping["response_embedding"]
            }
            self.redis.hset(key,mapping=insert_mapping)
            self.redis.expire(key,3600)
            logger.log_action("RedisService.insert_vector", "INFO", f"insert vector for text: {mapping['prompt']} and {mapping['response']}")
        except Exception as e:
            logger.log_action("RedisService.insert_vector", "ERROR", f"insert vector failed: {e}")

    def hybrid_search(self,index_name, session_id,query_vector, query_field, return_fields, k=3):

        # 转为小写以匹配存储的 session_id
        session_id_lower = session_id.lower()
        # 转义特殊字符（如 -）
        escaped_session_id = session_id_lower.replace("-", "\\-")
        base_query = f"@session_id:{{{escaped_session_id}}} => [KNN {k} @{query_field} $vec AS score]"
        query_params = {"vec": query_vector}
        query = Query(base_query).sort_by("score").return_fields(*return_fields).paging(0, k).dialect(3)
        try:
            result = self.redis.ft(index_name).search(
                query=query,
                query_params=query_params
            )
            logger.log_action("RedisService.hybrid_search", "INFO", f"hybrid search use {base_query} result: {result}")
            return result
        except Exception as e:
            logger.log_action("RedisService.hybrid_search", "ERROR", f"hybrid search failed: {e}")
            return None
        
    def get_similar_text(self,query_result):
        similar_text=[]
        try:
            if query_result.total>0:
                for doc in query_result.docs:
                    similar_text.append(doc.title)
            logger.log_action("RedisService.get_similar_text", "INFO", f"get similar text: {similar_text}")
            return similar_text
        except Exception as e:
            logger.log_action("RedisService.get_similar_text", "ERROR", f"get similar text failed: {e}")

    def get_context_messages(self,session_id, query_embedding, max_context=3):
        try:
            result = self.hybrid_search(
                session_id=session_id,
                index_name=self.redis_index_params["index_name"],
                query_vector=query_embedding,
                query_field="prompt_embedding",
                return_fields=["prompt", "response"],
                k=max_context*2  # 获取双倍结果供筛选
            )
            
            context = []
            if result and result.total > 0:
                sorted_docs = sorted(result.docs, 
                                key=lambda x: float(x.id.split(":")[-1]),
                                reverse=True)[:max_context]
                for doc in sorted_docs:
                    context.extend([
                        {"role": "user", "content": doc.prompt},
                        {"role": "assistant", "content": doc.response}
                    ])
            logger.log_action("RedisService.get_context_messages", "INFO", f"get context: {context}")
            return context
        except Exception as e:
            logger.log_action("RedisService.get_context_messages", "ERROR", f"get context faild: {e}")
            return []
        
    def update_user_info(self,session_id,content):
        try:
            key=f"{self.redis_index_params["index_name"]}:{session_id}:{int(time.time())}"
            mapping={
                "session_id":session_id,
                "user_info":content
            }
            self.redis.hset(key,mapping=mapping)
            self.redis.expire(key,3600)
            logger.log_action("RedisService.update_user_info", "INFO", f"update user info for session: {session_id}")
        except Exception as e:
            logger.log_action("RedisService.update_user_info", "ERROR", f"update user info failed: {e}")

    def get_all_user_info(self,session_id):
        user_info=""
        try:
            result=self.redis.hgetall(f"{self.redis_index_params["index_name"]}:{session_id}")
            for item in result:
                user_info+=result[item]["user_info"]
            logger.log_action("RedisService.get_all_user_info", "INFO", f"get user info for session: {session_id}")
            return user_info
        except Exception as e:
            logger.log_action("RedisService.get_all_user_info", "ERROR", f"get user info failed: {e}")
            return None