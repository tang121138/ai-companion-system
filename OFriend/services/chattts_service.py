from config import Config
from utils import logger
import ChatTTS
import torch._dynamo.config
import torch
import torchaudio
import time
import os

# 设置缓存编译后的图的数量
torch._dynamo.config.cache_size_limit = 64
# 忽略Dynamo错误
torch._dynamo.config.suppress_errors = True
# 设置了浮点矩阵乘法的计算精度
# 'high' 表示使用较高的精度进行计算，这可能会牺牲一些性能，但可以提高计算的准确性。
# 其他可能的选项包括 'medium' 和 'low'，分别对应不同的精度和性能权衡
torch.set_float32_matmul_precision('high')


class ChatTTService:
    def __init__(self):
        self.chattts_params = Config().params["chattts"]
        self.model = self.load_model()
        logger.log_action("ChatTTSSerice.__init__", "INFO", "ChatTTSSerice initialized.")
        pass

    def load_model(self) -> ChatTTS.Chat:
        try:
            chat = ChatTTS.Chat()
            chat.load(source='local', compile=True,
                      custom_path=self.chattts_params["model_path"], force_redownload=False)
            logger.log_action("ChatTTSSerice.load_model", "INFO", "load chattts model success")
            return chat
        except Exception as e:
            logger.log_action("ChatTTSSerice.load_model", "ERROR", f"load chattts model faild,error:{e}")

    def customed_infer(self, text, seed):
        try:
            torch.manual_seed(seed)
            speaker = self.model.sample_random_speaker()
            params_infer_code = self.model.InferCodeParams(
                spk_emb=speaker, temperature=0.1, top_P=.9, top_K=1
            )
            torch.manual_seed(seed)
            params_refine_text = self.model.RefineTextParams(prompt="[break_1][oral_1][laugh_0]", temperature=0.1,
                                                             top_P=.1, top_K=1, manual_seed=10)
            audio = self.model.infer(
                text, params_infer_code=params_infer_code, params_refine_text=params_refine_text, use_decoder=True
            )
            logger.log_action("ChatTTSSerice.customed_infer", "INFO", f"infer text -{text}- success")
            return audio
        except Exception as e:
            logger.log_action("ChatTTSSerice.customed_infer", "ERROR", f"infer text -{text}- faild,error:{e}")

    def save_audio(self, audio):
        save_audio_path = os.path.join(self.chattts_params["audio_save_path"], f"{int(time.time())}.wav")
        try:
            if not os.path.exists(self.chattts_params["audio_save_path"]):
                os.makedirs(self.chattts_params["audio_save_path"])

            torchaudio.save(save_audio_path, torch.from_numpy(
                audio[0]).unsqueeze(0), 24000, backend='soundfile')
            logger.log_action("ChatTTSSerice.save_audio", "INFO", f"save audio to {save_audio_path} success")
            return save_audio_path
        except Exception as e:
            logger.log_action("ChatTTSSerice.save_audio", "ERROR", f"save audio to {save_audio_path} faild,error:{e}")