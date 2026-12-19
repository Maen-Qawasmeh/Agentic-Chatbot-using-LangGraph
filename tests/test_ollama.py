import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
    temperature=float(os.getenv("TEMPERATURE", "0.3"))
)

response = llm.invoke("Hello! Introduce yourself briefly.")

print(response.content)