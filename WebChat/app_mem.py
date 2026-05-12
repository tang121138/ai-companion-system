import streamlit as st
import openai
import pandas as pd
from datetime import datetime
import logging

# 设置日志记录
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

# 初始化session状态
if "messages" not in st.session_state:
    st.session_state.messages = []
if "token_usage" not in st.session_state:
    st.session_state.token_usage = []
if "model_usage" not in st.session_state:
    st.session_state.model_usage = {"deepseek-v3": 0, "deepseek-r1": 0}
if "enable_memory" not in st.session_state:
    st.session_state.enable_memory = True
if "memory_rounds" not in st.session_state:
    st.session_state.memory_rounds = 5

# 页面布局设置
st.set_page_config(page_title="DeepSeek Chat", layout="wide", page_icon="🤖")

# 配置OpenAI客户端
def get_client():
    try:
        log_action("GET_CLIENT", "INFO", "get client success")
        return openai.OpenAI(
            base_url=st.secrets['base_url'],
            api_key=st.secrets['api_key']
        )
    except Exception as e:
        log_action("GET_CLIENT", "ERROR", f"get client faild:{e}")

# 侧边栏设置
with st.sidebar:
    st.header("API Settings")
    
    # API参数设置
    model_name = st.selectbox("Model", ["deepseek-v3", "deepseek-r1"])
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, step=0.1)
    max_tokens = st.number_input("Max Tokens", 50, 4000, 1000)
    enable_memory=st.radio("Enable Memory",[True,False])
    st.session_state.enable_memory=enable_memory
    memory_rounds=st.slider("Memory Rounds", 1, 5, step=1, disabled=not st.session_state.enable_memory)
    st.session_state.memory_rounds=memory_rounds

    st.info(f"Selected Model: {model_name}")
    
    st.markdown("---")
    st.header("Token Usage")
    
    # Token统计展示
    if st.session_state.token_usage:
        df = pd.DataFrame(st.session_state.token_usage)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["cumulative_total"] = df["total_tokens"].cumsum() # 计算累积和
        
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
    
    # 模型使用统计展示
    if st.session_state.model_usage:
        model_usage_df = pd.DataFrame(list(st.session_state.model_usage.items()), columns=["Model", "Usage"])
        st.bar_chart(model_usage_df.set_index("Model"),color=["#FFF44F"])
    else:
        st.warning("No usage data yet")

# 主界面布局
st.title("DeepSeek Chat")

# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("请输入您的问题...", key="input"):
    # 保存用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 调用API
    try:
        client = get_client()
        if st.session_state.enable_memory:
            messages = [{"role": item["role"], "content": item["content"]} for item in st.session_state.messages[-st.session_state.memory_rounds:]]
        else:
            messages = [{"role": "user", "content": prompt}]
        
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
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
    reasoning_content= "<think>"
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

    
    # 保存助手消息和token使用记录
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    prompt_tokens = len(prompt) // 4  # 更精确的估算可替换为tokenizer
    st.session_state.token_usage.append({
        "timestamp": datetime.now().isoformat(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    })
    
    # 更新模型使用次数
    st.session_state.model_usage[model_name] += 1
    
    # 刷新页面更新统计
    st.rerun()
