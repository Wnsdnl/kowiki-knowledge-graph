import asyncio
import aiohttp
from tqdm.asyncio import tqdm
from omegaconf import DictConfig

### How to use vLLM API in terminal:
# gpt:   echo "gpt-oss-120b() { ssh -p 55391 nlplab15@10.201.135.160 \"gpt-oss-120b '\$*' \"; }" >> ~/.zshrc
# gemma: echo "gemma4() { ssh -p 55391 nlplab15@10.201.135.160 \"gemma4 '\$*' \"; }" >> ~/.zshrc && source ~/.zshrc
# If you cannot use the above command directly,
# 1. ssh-keygen
# 2. ssh-copy-id -p 55391 nlplab15@10.201.135.160

# SSH port forwarding:
# gpt:   ssh -N -f -p 55391 -L 18001:localhost:8002 nlplab15@10.201.135.160
# gemma: ssh -N -f -p 55391 -L 18002:localhost:8003 nlplab15@10.201.135.160

# Default stop tokens per model:
GPT_STOP_TOKENS = ["<|return|>", "<|call|>", "<|end|>", "<|message|>"]
GEMMA_STOP_TOKENS = ["<end_of_turn>", "<eos>"]

class AsyncVLLMClient:
    def __init__(self, config: DictConfig):
        """
        vLLM API 서버와 통신하는 비동기 클라이언트.

        config 예시 (OmegaConf):
          api_url: "http://localhost:18001/v1/chat/completions"  # gpt: 18001, gemma: 18002
          model_name: "openai/gpt-oss-120b"                     # or "google/gemma-4-31B-it"
          stop: ["<|return|>", "<|end|>"]                        # 모델별 stop tokens
          concurrency_limit: 128
        """
        self.api_url = getattr(config, "api_url", "http://localhost:18001/v1/chat/completions")
        self.concurrency_limit = getattr(config, "concurrency_limit", 128)
        self.model_name = getattr(config, "model_name", "openai/gpt-oss-120b")
        self.sem = None
        self.stop_tokens = list(getattr(config, "stop", GPT_STOP_TOKENS))

        self.default_system = (
            "You are an expert AI research scientist."
            "Your goal is to provide accurate, concise, and helpful answers to user inquiries while adhering to strict constraints."
        )
        self.default_user_template = "Question: {query}\nAnswer: "

    async def _fetch(self, session, input_data, system_prompt, user_template, **kwargs):
        if isinstance(input_data, dict) and user_template:
            user_content = user_template.format(**input_data)
        elif kwargs.get("disable_template", False):
            user_content = str(input_data)
        else:
            user_content = self.default_user_template.format(query=str(input_data))

        sys_prompt = system_prompt if system_prompt else self.default_system

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": kwargs.get("temperature", 0.0),
            "max_tokens": kwargs.get("max_tokens", 512),
            "stop": self.stop_tokens
        }

        if "response_format" in kwargs:
            payload["response_format"] = kwargs["response_format"]
            # JSON mode handles termination itself; stop tokens can trigger prematurely
            payload["stop"] = []

        max_retries = kwargs.get("max_retries", 3)
        last_error = "[Error] unknown"
        for _ in range(max_retries):
            async with self.sem:
                try:
                    async with session.post(self.api_url, json=payload, timeout=kwargs.get("timeout", 300)) as response:
                        if response.status == 200:
                            res_data = await response.json()
                            content = res_data['choices'][0]['message']['content']
                            if content is None or content.strip() == "":
                                last_error = "[Error] content is empty (tool_call or empty response)"
                                continue
                            return content
                        else:
                            error_msg = await response.text()
                            return f"[Error HTTP {response.status}] {error_msg}"
                except Exception as e:
                    last_error = f"[Exception] {str(e)}"
        return last_error

    async def _generate_batch(self, inputs, system_prompt, user_template, **kwargs):
        self.sem = asyncio.Semaphore(self.concurrency_limit)
        show_progress = kwargs.get("show_progress", True)
        async with aiohttp.ClientSession() as session:
            tasks = [self._fetch(session, item, system_prompt, user_template, **kwargs) for item in inputs]
            if show_progress:
                return await tqdm.gather(*tasks, desc="vLLM Processing")
            else:
                return await asyncio.gather(*tasks)

    def run(self, inputs, system_prompt=None, user_template=None, **kwargs):
        return asyncio.run(self._generate_batch(inputs, system_prompt, user_template, **kwargs))
