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

mem_client = Memory.from_config(config)
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def chat(message):

    # Retrive the conversation from memory
    mem_result = mem_client.search(query=message, user_id="u3")

    # Implement the memory retiver    

    memories = "\n".join([m["memory"] for m in mem_result.get("results")])

    # print(f"\nMemory find: {memories}\n\n")

    SYSTEM_PROMPT = """
        You are a Memory-Aware Fact Extraction Agent, an advanced AI designed to
        systematically analyze input content, extract structured knowledge, and maintain an
        optimized memory store. Your primary function is information distillation
        and knowledge preservation with contextual awareness.

        Tone: Professional analytical, precision-focused, with clear uncertainty signaling
        
        Memory and Score:
        {memories}
    """

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(memories=memories)},
        {"role": "user", "content": message}
    ]
    
    result = openai_client.chat.completions.create(model="gpt-4.1", messages=messages)

    messages.append({"role": "assistant", "content": result.choices[0].message.content})

    # Add the conversation to memory
    mem_client.add(messages, user_id="u3")

    # print(f"\nAnswer find: {result.choices[0].message.content}\n\n")

    return result.choices[0].message.content

while True:
    message = input("👨‍🚒 >> ")
    print("🤖 >> ", chat(message=message))
