import streamlit as st
from utils import logger
class Config:
    def __init__(self):
        self.params = {section: self.__get_params(section) for section in ["llm", "models", "redis", "indices", "embedding", "chattts"]}
        logger.log_action("Config.__init__", "INFO", "Config initialized.")
        pass
    def __get_params(self,section):
        try:
            if section in st.secrets:
                logger.log_action("Config.__get_params", "INFO", f"section: {section} found.")
                return st.secrets[section]
        except Exception as e:
            logger.log_action("Config.__get_params", "ERROR", f"Error: {e}")
            return None
        
    