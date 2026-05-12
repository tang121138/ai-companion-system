import openai
from config import Config
from utils import logger
import streamlit as st
from services.prompt_template import role_prompt,reasoning_prompt,emotion_prompt
import re
import json

class ChatService:
    def __init__(self):
        self.llm_params=Config().params["llm"]
        self.client=self.get_openai_client()
        logger.log_action("ChatService.__init__", "INFO", "ChatService initialized.")

    def get_openai_client(self) -> openai.OpenAI:
        try:
            client=openai.OpenAI(**self.llm_params)
            logger.log_action("ChatService.get_openai_client", "INFO", "OpenAI client initialized.")
            return client
        except Exception as e:
            logger.log_action("ChatService.get_openai_client", "ERROR", f"Error: {e}")
            return None
        
    def get_response(self,model_name,user_prompt,system_prompt):
        try:
            response=self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=False
            )
            logger.log_action("ChatService.get_response", "INFO", f"response: {response}")
            return response.choices[0].message.content
        except Exception as e:
            logger.log_action("ChatService.get_response", "ERROR", f"Error: {e}")
            return None
        
    def get_response_with_stream(self,model_name,user_prompt,system_prompt):
        try:
            response=self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=True
            )
            output_text=st.empty()
            full_response_text=""
            for chunk in response:
                chunk_content=chunk.choices[0].delta.content
                if chunk_content:
                    full_response_text+=chunk_content
                    output_text.markdown(full_response_text+"▌")
            logger.log_action("ChatService.get_response_with_stream", "INFO", f"response: {response}")
            return full_response_text
        except Exception as e:
            logger.log_action("ChatService.get_response_with_stream", "ERROR", f"Error: {e}")
            return None
        
    def chat(self,model_name,prompt,context_messages=None):
        response,infered_user_info='',''
        try:
            infered_user_info=self.get_response(model_name,prompt,reasoning_prompt)
            if infered_user_info:
                system_prompt=role_prompt+infered_user_info
            else:
                system_prompt=role_prompt
            if context_messages:
                prompt+=f"上下文信息为:{context_messages}"
            response=self.get_response_with_stream(model_name,prompt,system_prompt)
            logger.log_action("ChatService.chat","INFO",f"chat with llm use system prompt success")
            return response,infered_user_info
        except Exception as e:
            logger.log_action("ChatService.chat","ERROR",f"chat with llm faild,error:{e}")
            return prompt,infered_user_info
        
    def extract_json(self,content):
        json_block_pattern = re.compile(r'```json\s*(.*?)\s*```', re.DOTALL)
        match = json_block_pattern.search(content)
        
        if match:
            json_str = match.group(1).strip()
        else:
            json_str = content.strip()
        try:
            logger.log_action("ChatService.extract_json","INFO","extract json from response success")
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.log_action("ChatService.extract_json","ERROR",f"extract json from response faild,error:{e}")
    
    def get_emotion(self,model_name,user_info):
        emotion={"emotion":"peaceful","value":0.5,"color":"#cbf1f5"}
        try:
            if user_info:
                emotion_json_string=self.get_response(model_name,user_info,emotion_prompt)
                logger.log_action("ChatService.get_emotion","INFO","get user emotion info success")
                emotion=self.extract_json(emotion_json_string)
                return emotion
        except Exception as e:
            logger.log_action("ChatService.get_emotion","ERROR",f"get user emotion info faild,error:{e}")
            return emotion
        
