# %%
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from typing import TypedDict, Literal, Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from dotenv import load_dotenv
import os
from pydantic import BaseModel, Field

# %%
load_dotenv()  # Load environment variables from .env file
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or os.environ.get("GROK_API_KEY")

# %%
llm = ChatOpenAI(
    temperature=0,
    model="openai/gpt-oss-20b",
    api_key= GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

# %%
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# %%
def chat_node(state: ChatState):
    messages = state['messages'] #take user query from state
    response = llm.invoke(messages) #send to llm - inference
    return {'messages': [response]}

# %%

checkpoint = MemorySaver()

graph = StateGraph(ChatState)

#add nodes
graph.add_node('chat_node', chat_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

chatbot = graph.compile(checkpointer=checkpoint)





# # %%
# while True:
#     user_message = input('type here')
#     print('user:', user_message)

#     if user_message.strip().lower() in ['exit', 'quit', 'bye']:
#         break
#     response = chatbot.invoke({'messages': [HumanMessage(content=user_message)]}, config=config)
#     print('AI:', response['messages'][-1].content)


