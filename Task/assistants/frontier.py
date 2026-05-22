from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

class FrontierAssistant:

    def __init__(self):

        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        self.system_prompt = (
            "You are a helpful, safe, and intelligent AI assistant. "
            "Answer clearly and avoid harmful responses."
        )

    def generate_response(self, history, user_message):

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

        response = self.client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=256
        )

        return response.choices[0].message.content