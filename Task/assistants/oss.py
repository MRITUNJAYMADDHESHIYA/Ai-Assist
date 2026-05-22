import warnings
warnings.filterwarnings("ignore")

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


class OSSAssistant:

    def __init__(self):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        # VERY STABLE MODEL
        self.model_name = (
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float32
        ).to(self.device)

        self.system_prompt = (
            "You are a helpful AI assistant."
        )

    def generate_response(
        self,
        history,
        user_message
    ):

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            }
        ]

        messages.extend(history)

        messages.append(
            {
                "role": "user",
                "content": user_message
            }
        )

        prompt = ""

        for msg in messages:
            prompt += (
                f"{msg['role']}: "
                f"{msg['content']}\n"
            )

        prompt += "assistant:"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return response.split("assistant:")[-1].strip()