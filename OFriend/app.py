import streamlit as st
from config import Config
import uuid
from services.init_service import init_redis, init_chat, init_embedding,init_chattts
from services.prompt_template import init_message
import time


st.set_page_config(page_title="Chat", layout="wide", page_icon="🤖")
st.title("O'Friend ")

def init():
    if "session" not in st.session_state:
        namespace_custom = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
        name_custom="user"
        session_id = str(uuid.uuid5(namespace_custom,name_custom))
        created_time = int(time.time())
        st.session_state.session = {
            "session_id": session_id,
            "created_time": created_time,
            "messages": [{"role": "assistant", "content": init_message}],
            "utils": {
                "redis_utils": init_redis(),
                "chat_utils": init_chat(),
                "chattts_utils": init_chattts(),
                "embedding_utils": init_embedding()
            },
            "emotion":{"emotion":"peaceful","value":0.5,"color":"#cbf1f5"}
        }
    return st.session_state.session["session_id"], st.session_state.session["created_time"]

def get_session():
    return st.session_state.session
def get_emotion_data(current_session):
    emotion_data={}
    emotion_data[current_session["emotion"]["emotion"].upper()]=current_session["emotion"]["value"]
    emotion_color=current_session["emotion"]["color"]
    return emotion_data,emotion_color

def main(session_id):

    current_session=get_session()

    with st.sidebar:
        model_name = st.selectbox("Model", Config().params["models"]["model_list"])
        role_name=st.selectbox("Role",["man","woman"])
        role_seed_idx=0 if role_name=="man" else 1
        st.audio(f"examples/{role_name}.wav")
        role_seed=current_session["utils"]["chattts_utils"].chattts_params["voice_seed"][role_seed_idx]
        history_window=st.slider("History",min_value=2,max_value=5,step=1)
        emotion_data,emotion_color=get_emotion_data(current_session)
        st.bar_chart(emotion_data,color=emotion_color,horizontal=True,use_container_width=True,height=100)
    
    for message in current_session["messages"]:
        if message["role"] in ["user","assistant"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        else:
            with st.chat_message("ai"):
                st.audio(message["content"])

    if prompt := st.chat_input("Please input your question...", key="input"):
        history_count=min(history_window,len(current_session["messages"]))
        history=[]
        if history_count>1:
            for item in current_session["messages"][-history_count:]:
                history.append({"role": item["role"], "content": item["content"]})
        prompt_embedding=current_session["utils"]["embedding_utils"].get_embedding(prompt)
        context_messages=current_session["utils"]["redis_utils"].get_context_messages(session_id,prompt_embedding)
        full_context_content=context_messages+history

        with st.spinner("thinking.."):
            with st.chat_message("assistant"):
                response,infered_user_info=current_session["utils"]["chat_utils"].chat(model_name,prompt,full_context_content)
                audio_file=current_session["utils"]["chattts_utils"].customed_infer(response,role_seed)
                saved_audio_path=current_session["utils"]["chattts_utils"].save_audio(audio_file)
        st.audio(saved_audio_path,autoplay=True,format="audio/wav")
        emotion_json_string=current_session["utils"]["chat_utils"].get_emotion(model_name,infered_user_info)
        print(emotion_json_string)
        current_session["emotion"]=emotion_json_string
        current_session["messages"].extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
            {"role":"chattts","content":saved_audio_path}
        ])
        insert_mapping={
            "session_id":session_id,
            "prompt":prompt,
            "response":response,
            "prompt_embedding":current_session["utils"]["embedding_utils"].get_embedding(prompt),
            "response_embedding":current_session["utils"]["embedding_utils"].get_embedding(response)
        }
        current_session["utils"]["redis_utils"].insert_vector(insert_mapping)
        current_session["utils"]["redis_utils"].update_user_info(session_id,infered_user_info)
        st.rerun()

if __name__=="__main__":
    session_id,created_time=init()
    main(session_id)
        
