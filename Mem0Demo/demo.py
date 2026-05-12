import logging
from mem0 import MemoryClient
from openai import OpenAI
from config import *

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
        client=OpenAI(base_url=openai_base_url,api_key=openai_api_key)
        log_action("OpenAI","INFO",f"create client success")
        return client
    except Exception as e:
        log_action("OpenAI","ERROR",f"create openai client faild,error:{e}")

def init_mem() -> MemoryClient:
    try:
        mem=MemoryClient(api_key=mem0_key
                         ,org_id=mem0_org_id
                         ,project_id=mem0_project_id
                         )
        log_action("Memory","INFO","create memory client success")
        return mem
    except Exception as e:
        log_action("Memory","ERROR",f"create memory client faild,error:{e}")


def add_memory(mem_client:MemoryClient,messages,user_id,meta_data):
    try:
        if isinstance(messages,list):
            mem_client.add(messages,user_id=user_id,output_format='v1.1',meta_data=meta_data)
            log_action("Add Memory","INFO","add memory success")
    except Exception as e:
        log_action("Add Memory","ERROR",f"add memory faild,error:{e}")

def get_all_memory(mem_client:MemoryClient,user_id):
    try:
        result=mem_client.get_all(user_id=user_id,version="v2")
        if len(result) > 0:
            log_action("Get All Memory","INFO","get all memory success")
            return result
    except Exception as e:
        log_action("Get All Memeory","ERROR",f"get all memory faild,error:{e}")

def chat_with_llm(openai_client:OpenAI,prompt,model_name):
    try:
        response=openai_client.chat.completions.create(
            model=model_name
            ,messages=[{"role":"user","content":prompt}]
            ,stream=False
        )
        log_action("Chat","INFO","chat with llm success")
        return response.choices[0].message.content
    except Exception as e:
        log_action("Chat","ERROR",f"chat with llm faild,error:{e}")


if __name__ == "__main__":
    openai_client=init_openai()
    mem0_client=init_mem()

    user_id="demo"

    model_name="deepseek-v3"
    prompt="生成一首描述西湖的七言绝句"
    response=chat_with_llm(openai_client,prompt,model_name)

    # messages=[
    #     {"role":"user","content":prompt},
    #     {"role":"assistant","content":response}
    # ]
    messages = [
    {"role": "user", "content": "Hi, I'm Alex. I'm a vegetarian and I'm allergic to nuts."},
    {"role": "assistant", "content": "Hello Alex! I've noted that you're a vegetarian and have a nut allergy. I'll keep this in mind for any food-related recommendations or discussions."}
]

    add_memory(mem0_client,messages,user_id)

    for item in get_all_memory(mem0_client,user_id):
        print(item)

    
