import streamlit as st
from mem0 import MemoryClient
from openai import OpenAI
import uuid
import logging
import time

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

# 初始化客户端
def init_mem_client() -> MemoryClient:
    try:
        mem=MemoryClient(api_key=st.secrets["mem_key"]
                         ,org_id=st.secrets["mem_org_id"]
                         ,project_id=st.secrets["mem_project_id"]
                         )
        log_action("Memory","INFO","create memory client success")
        return mem
    except Exception as e:
        log_action("Memory","ERROR",f"create memory client faild,error:{e}")

def init_openai_client() -> OpenAI:
    try:
        client=OpenAI(base_url=st.secrets['base_url'],api_key=st.secrets['api_key'])
        log_action("OpenAI","INFO",f"create client success")
        return client
    except Exception as e:
        log_action("OpenAI","ERROR",f"create openai client faild,error:{e}")

# 创建或获取当前会话
def get_current_session(mem0_client):
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
        
    # 检查会话是否存在
    sessions = mem0_client.sessions.list()
    if st.session_state.session_id not in [s.id for s in sessions]:
        mem0_client.sessions.create(session_id=st.session_state.session_id)  # 修改此行
    
    return st.session_state.session_id

# 保存对话到记忆
def save_to_memory(mem0_client:MemoryClient, session_id, user_input, ai_response):
    try:
        mem0_client.add(
            messages=[{"role":"user","content":user_input},{"role":"assistant","content":ai_response}]
            ,session_id=session_id
            ,create_at=time.time()
        )
        log_action("Save Memory","INFO","save memeory success")
    except Exception as e:
        log_action("Save Memory","ERROR","save memeory faild,error:{e}")
    

# 获取相关记忆
def get_relevant_memories(mem0_client:MemoryClient, session_id, query):
    memory_result=[]
    try:
        result=mem0_client.search(
            query=query
            ,version="v2"
            ,filters={"AND":[
                {"session_id":session_id}
                ,{"create_at":{"lte":time.time()}}
            ]}
            ,limit=5
        )
        if len(result)>0:
            memory_result=[item['memory'] for item in result]
        log_action("Get Memory","INFO","get memory success")
        return memory_result
    except Exception as e:
        log_action("Get Memeory","ERROR",f"get memory faild,error:{e}")
    

# 生成带上下文的prompt
def build_context_prompt(query, memories):
    context = "\n".join(memories)
    return f"""
    以下是之前的对话上下文：
    {context}
    
    当前用户的新问题：{query}
    请根据上下文提供最合适的回答：
    """

# 生成AI响应
def generate_response(deepseek_client, prompt):
    return deepseek_client.chat_completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    ).choices[0].message.content

# Streamlit界面
def main():
    st.title("🧠 大模型长期记忆演示")
    
    # 初始化客户端
    mem0_client, deepseek_client = setup_clients()
    
    # 会话管理
    session_id = get_current_session(mem0_client)
    
    # 侧边栏控制
    with st.sidebar:
        st.header("会话管理")
        if st.button("新建会话"):
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
            
        # 显示历史会话
        st.subheader("历史会话")
        sessions = mem0_client.sessions.list()
        for session in sessions:
            if st.button(f"会话：{session.id[:8]}", key=session.id):
                st.session_state.session_id = session.id
                st.rerun()
    
    # 聊天界面
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # 显示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # 用户输入
    if user_input := st.chat_input("请输入您的问题..."):
        # 添加用户消息
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        
        try:
            # 获取相关记忆
            memories = get_relevant_memories(mem0_client, session_id, user_input)
            
            # 构建带上下文的prompt
            prompt = build_context_prompt(user_input, memories)
            
            # 生成响应
            with st.spinner("AI正在思考..."):
                ai_response = generate_response(deepseek_client, prompt)
            
            # 添加AI响应
            with st.chat_message("assistant"):
                st.markdown(ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})
            
            # 保存到记忆
            save_to_memory(mem0_client, session_id, user_input, ai_response)
            
        except Exception as e:
            st.error(f"发生错误：{str(e)}")

if __name__ == "__main__":
    main()
