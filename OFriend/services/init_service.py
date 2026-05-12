from services.redis_service import RedisService
from services.chat_service import ChatService
from services.chattts_service import ChatTTService
from services.embedding_services import EmbeddingService
from redis.commands.search.field import TextField,VectorField,TagField
from redis.commands.search.indexDefinition import IndexDefinition
import streamlit as st

@st.cache_resource
def init_redis():
    redis_utils=RedisService()
    init_create_redis_index(redis_utils)
    return redis_utils
@st.cache_resource
def init_chat():
    return ChatService()
@st.cache_resource
def init_chattts():
    return ChatTTService()
@st.cache_resource
def init_embedding():
    return EmbeddingService()

def init_create_redis_index(redis_utils:RedisService):
    schema = (
        TagField("session_id"),
        TextField("prompt"),
        TextField("response"),
        VectorField("prompt_embedding", "FLAT", {
            "TYPE": "FLOAT32",
            "DIM": 768,
            "DISTANCE_METRIC": "COSINE"
        }),
        VectorField("response_embedding", "FLAT", {
            "TYPE": "FLOAT32",
            "DIM": 768,
            "DISTANCE_METRIC": "COSINE"
        })
        )
    definition=IndexDefinition(prefix=f'{redis_utils.redis_index_params["index_name"]}:')
    redis_utils.create_vector_index(schema,definition)
