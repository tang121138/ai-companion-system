import streamlit as st
import openai
import pandas as pd
from datetime import datetime
import logging
import uuid
from mem_tools import *

# 设置日志记录（保持不变）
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

# 会话状态初始化
if "sessions" not in st.session_state:
    initial_session_id = str(uuid.uuid4())
    st.session_state.sessions = {
        initial_session_id: {
            "messages": [],
            "token_usage": [],
            "model_usage": {"deepseek-v3": 0, "deepseek-r1": 0},
            "created_time": datetime.now().isoformat(),
            "last_active": datetime.now().isoformat()
        }
    }
    st.session_state.current_session_id = initial_session_id

# 获取当前会话的快捷方式
def get_current_session():
    return st.session_state.sessions[st.session_state.current_session_id]

# 在初始化session状态后添加Redis配置
REDIS_PARAMS = {
    "host": st.secrets.redis.host,
    "port": st.secrets.redis.port,
    "password": st.secrets.redis.password,
    "decode_responses": False
}

VECTOR_INDEX_NAME = "chat_vectors"
VECTOR_DIM = 768

# 初始化Redis连接和索引
if "redis_conn" not in st.session_state:
    try:
        st.session_state.redis_conn = get_redis_conn(REDIS_PARAMS)
        # 创建向量索引
        schema = (
            TextField("prompt"),
            TextField("response"),
            TextField("session_id"),
            VectorField("prompt_embedding", "FLAT", {
                "TYPE": "FLOAT32",
                "DIM": VECTOR_DIM,
                "DISTANCE_METRIC": "COSINE"
            }),
            VectorField("response_embedding", "FLAT", {
                "TYPE": "FLOAT32",
                "DIM": VECTOR_DIM,
                "DISTANCE_METRIC": "COSINE"
            })
        )
        definition = IndexDefinition(prefix=[f"{VECTOR_INDEX_NAME}:"])
        create_vector_index(
            st.session_state.redis_conn,
            VECTOR_INDEX_NAME,
            schema,
            definition
        )
    except Exception as e:
        log_action("Init Redis", "ERROR", f"init redis faild: {e}")
        st.stop()


# 页面布局设置
st.set_page_config(page_title="DeepSeek Chat", layout="wide", page_icon="🤖")

# 配置OpenAI客户端（保持不变）
def get_client():
    try:
        log_action("Get Client", "INFO", "get client success")
        return openai.OpenAI(
            base_url=st.secrets['base_url'],
            api_key=st.secrets['api_key']
        )
    except Exception as e:
        log_action("Get Client", "ERROR", f"get client faild:{e}")

# 侧边栏设置
with st.sidebar:
    st.header("API Settings")
    
    # API参数设置
    model_name = st.selectbox("Model", ["deepseek-v3", "deepseek-r1"])
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, step=0.1)
    max_tokens = st.number_input("Max Tokens", 50, 4000, 1000)

    st.toast(f"Selected Model: {model_name}",icon="🔔")
    
    st.markdown("---")
    st.header("Session Management")
    
    # 新建会话按钮
    if st.button("New Session", help="Create a new chat session"):
        new_session_id = str(uuid.uuid4())
        st.session_state.sessions[new_session_id] = {
            "messages": [],
            "token_usage": [],
            "model_usage": {"deepseek-v3": 0, "deepseek-r1": 0},
            "created_time": datetime.now().isoformat(),
            "last_active": datetime.now().isoformat()
        }
        st.session_state.current_session_id = new_session_id
        st.toast(f"New session created! ID: {new_session_id[:8]}", icon="✨")
    
    # 会话列表显示
    st.subheader("Active Sessions")
    for session_id in list(st.session_state.sessions.keys()):
        session = st.session_state.sessions[session_id]
        is_current = session_id == st.session_state.current_session_id
        emoji = "🌟" if is_current else "💬"
        
        col1, col2, col3 = st.columns([0.6, 0.2, 0.2])
        with col1:
            btn_text = f"{emoji} {session_id[:8]}"
            if st.button(
                btn_text,
                key=f"select_{session_id}",
                help=f"Created: {session['created_time']}\nLast active: {session['last_active']}",
                disabled=is_current,
                use_container_width=True
            ):
                st.session_state.current_session_id = session_id
                st.rerun()
        
        with col2:
            st.caption(datetime.fromisoformat(session["created_time"]).strftime("%m-%d %H:%M"))
        
        with col3:
            if len(st.session_state.sessions) > 1:
                if st.button(
                    "🗑️",
                    key=f"delete_{session_id}",
                    help="Delete this session",
                    disabled=is_current,
                    type="secondary"
                ):
                    del st.session_state.sessions[session_id]
                    if session_id == st.session_state.current_session_id:
                        st.session_state.current_session_id = next(iter(st.session_state.sessions))
                    st.rerun()

    st.markdown("---")
    
    # Token Usage显示
    current_session = get_current_session()
    st.header("Token Usage")
    if current_session["token_usage"]:
        df = pd.DataFrame(current_session["token_usage"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["cumulative_total"] = df["total_tokens"].cumsum()
        
        st.area_chart(
            df,
            x="timestamp",
            y="cumulative_total",
            use_container_width=True,
            color="#002FA7"
        )
        
        latest = df.iloc[-1]
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Tokens", latest["cumulative_total"])
        with col2:
            st.metric("Last Used", latest["total_tokens"])
    else:
        st.warning("No usage data yet")
    
    st.markdown("---")
    st.header("Model Usage")
    
    # Model Usage显示
    model_usage_df = pd.DataFrame(
        list(current_session["model_usage"].items()), 
        columns=["Model", "Usage"]
    )
    st.bar_chart(model_usage_df.set_index("Model"), color=["#FFF44F"])

# 主界面布局
current_session = get_current_session()
st.title(f"DeepSeek Chat - Session {st.session_state.current_session_id[:8]}")
st.caption(f"Created at: {datetime.fromisoformat(current_session['created_time']).strftime('%Y-%m-%d %H:%M:%S')}")

# 显示历史消息
for message in current_session["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 聊天输入处理
if prompt := st.chat_input("Please input your question...", key="input"):
    current_session = get_current_session()
    session_id = st.session_state.current_session_id
    
    # 获取上下文
    context_messages = get_context_messages(st.session_state.redis_conn,VECTOR_INDEX_NAME,session_id, prompt)
    
    # 保存用户消息到当前会话
    current_session["messages"].append({"role": "user", "content": prompt})
    current_session["last_active"] = datetime.now().isoformat()
    
    with st.chat_message("user"):
        st.markdown(prompt)

    # 调用API
    try:
        client = get_client()
        # 合并上下文和当前对话
        full_messages = context_messages + current_session["messages"][-3:]  # 限制最近3条
        
        response = client.chat.completions.create(
            model=model_name,
            messages=full_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )
        log_action("CHAT", "INFO", f"chat with model {model_name} success")
    except Exception as e:
        log_action("CHAT", "ERROR", f"chat with {model_name} faild:{e}")
        st.stop()

    # 流式处理响应
    full_response = ""
    reasoning_content= ""
    reasoning_placeholder = st.empty()
    message_placeholder = st.empty()
    completion_tokens = 0
    
    with st.chat_message("assistant"):
        with st.spinner("thinking..."):
            for chunk in response:
                if model_name == "deepseek-r1":
                    if chunk.choices[0].delta.reasoning_content:
                        reasoning_content += chunk.choices[0].delta.reasoning_content
                        reasoning_placeholder.markdown(reasoning_content)
                    elif chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(full_response + "▌")
                else:
                    if chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(full_response + "▌")

                if chunk.usage:
                    completion_tokens = chunk.usage.completion_tokens

    # 保存响应到当前会话
    try:
        insert_vector(
            redis_conn=st.session_state.redis_conn,
            index_name=VECTOR_INDEX_NAME,
            mapping={
                "session_id": session_id,
                "prompt": prompt,
                "response": full_response
            }
        )
        log_action("Save Memeory", "INFO", "save memory success")
    except Exception as e:
        log_action("Save Memory", "ERROR", f"save memory faild: {e}")

    current_session["messages"].append({"role": "assistant", "content": full_response})
    prompt_tokens = len(prompt) // 4
    
    current_session["token_usage"].append({
        "timestamp": datetime.now().isoformat(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    })
    
    current_session["model_usage"][model_name] += 1
    current_session["last_active"] = datetime.now().isoformat()
