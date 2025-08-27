from mem0 import Memory
import os
from openai import OpenAI

from dotenv import load_dotenv


load_dotenv()

config = {
    "version": "v1.1",
    "embedder": {
        "provider": "openai",
        "config": {"api_key": os.getenv("OPENAI_API_KEY"), "model": "text-embedding-3-small"},
    },
    "llm": {"provider": "openai", "config": {"api_key": os.getenv("OPENAI_API_KEY"), "model": "gpt-4.1"}},
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": os.getenv("QDRANT_HOST"),
            "port": os.getenv("QDRANT_PORT"),            
        }
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": os.getenv("NEO4J_URL"),
            "username": os.getenv("NEO4J_USERNAME"),
            "password": os.getenv("NEO4J_PASSWORD"),
        }
    }
}

mem_client = Memory(config=config)
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def chat(message):
    messages = [
        {"role": "user", "content": message}
    ]
    result = openai_client.chat.completions.create(model="gpt-4.1", messages=messages)

    messages.append({"role": "assistant", "content": result.choices[0].message.content})

    return result.choices[0].message.content

while True:
    message = input("👨‍🚒>> ")
    print("🤖>> ", chat(message=message))
