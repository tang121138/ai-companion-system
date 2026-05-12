from openai import OpenAI
from mem0 import MemoryClient
import streamlit as st
import logging
from uuid import uuid5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def log_action(action: str, status: str, message: str = ""):
    """通用日志记录函数"""
    log_entry = f"{action} - {status} - {message}"
    logger.info(log_entry)
    if status == "ERROR":
        logger.error(log_entry)
    elif status == "WARNING":
        logger.warning(log_entry)

def init_openai() -> OpenAI:
    try:
        client=OpenAI(base_url=st.secrets['base_url'],api_key=st.secrets['api_key'])
        log_action("OpenAI","INFO",f"create client success")
        return client
    except Exception as e:
        log_action("OpenAI","ERROR",f"create openai client faild,error:{e}")

def init_mem() -> MemoryClient:
    try:
        mem=MemoryClient(api_key=st.secrets["mem0_key"]
                         ,org_id=st.secrets["mem0_org_id"]
                         ,project_id=st.secrets["mem0_project_id"]
                         )
        log_action("Memory","INFO","create memory client success")
        return mem
    except Exception as e:
        log_action("Memory","ERROR",f"create memory client faild,error:{e}")

def add_memory(mem_client:MemoryClient,messages,user_id):
    try:
        if isinstance(messages,list):
            mem_client.add(messages,user_id=user_id,output_format='v1.1')
            log_action("Add Memory","INFO","add memory success")
    except Exception as e:
        log_action("Add Memory","ERROR",f"add memory faild,error:{e}")

def retrieve_mem(mem_client:MemoryClient,query,user_id):
    try:
        if query:
            results=mem_client.search(
                query
                ,version="v2"
                ,filters={"user_id":user_id}
                )
            log_action("Retrieve Memory","INFO","retrieve memory success")
            return results
    except Exception as e:
        log_action("Retrieve Memory","ERROR",f"retrieve memory faild,error:{e}")

def get_all_mem(mem_client:MemoryClient,user_id):
    try:
        result=mem_client.get_all(user_id=user_id,version="v2")
        if len(result)>0:
            log_action("Get All Memory","ERROR","get all memory success")
            return result
    except Exception as e:
        log_action("Get All Memeory","ERROR",f"get all memory faild,error:{e}")

if __name__=='__main__':
    user_id="online_demo"
    messages = [
    {"role": "user", "content": "Hi, I'm online_demo. I'm a vegetarian and I'm allergic to nuts."},
    {"role": "assistant", "content": "Hello online_demom! I've noted that you're a vegetarian and have a nut allergy. I'll keep this in mind for any food-related recommendations or discussions."}
]
    prompt="What can I cook for dinner tonight?"
    mem_client=init_mem()

    add_memory(mem_client,messages,user_id)
    results=retrieve_mem(mem_client,prompt,user_id)
    print(results)
