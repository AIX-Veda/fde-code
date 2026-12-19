from groq import Groq as GroqClient
from groq.types.chat import ChatCompletionMessage


class Groq:
    def __init__(self, model: str):
        self.client = GroqClient()
        self.model = model

    def add_user_message(self, messages: list[dict], message):
        if isinstance(message, list):
            messages.extend(message)
        else:
            messages.append({"role": "user", "content": message})

    def add_assistant_message(
        self, messages: list[dict], message: ChatCompletionMessage
    ):
        assistant_message = {
            "role": "assistant",
            "content": message.content,
        }
        if message.tool_calls:
            assistant_message["tool_calls"] = [
                tool_call.model_dump(exclude_none=True)
                for tool_call in message.tool_calls
            ]
        messages.append(assistant_message)

    def text_from_message(self, message: ChatCompletionMessage) -> str:
        return message.content or ""

    def chat(self, messages, tools=None) -> ChatCompletionMessage:
        params = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            params["tools"] = tools

        response = self.client.chat.completions.create(**params)
        return response.choices[0].message
