from langchain_openai import ChatOpenAI
import os

def chat_model(model_name=None, temperature=0, base_url=None, max_tokens=None, api_key=None):
    """
    Wraps a chat LLM (e.g., OpenAI, Anthropic, Gemini) for use in LangChain graphs or nodes.

    You can replace the base_url and model_name to fit your provider.
    """
    model = ChatOpenAI(
        model_name=model_name,
        temperature=temperature,
        base_url=base_url,
        max_tokens=max_tokens,
        api_key=api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
    )
    return model