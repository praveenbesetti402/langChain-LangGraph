from typing import List, Sequence
from dotenv import load_dotenv
from langgraph.graph import END, MessageGraph
from langchain_core.messages import BaseMessage, HumanMessage
from chines import generation_chain, refelect_chain  

load_dotenv()

REFLECT = "refect"
GENERATE = "genrate"

graph = MessageGraph()

def generate_node(state):  
    return generation_chain.invoke({
        "messages": state
    })

def reflect_node(state): 
    response = refelect_chain.invoke({
        "messages": state
    })
    print(response)
    return  [HumanMessage(content=response.content)]  


graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)
graph.set_entry_point(GENERATE)

def should_continue(state):
    if len(state) > 3:  
        return END
    return REFLECT 

graph.add_conditional_edges(GENERATE, should_continue)
graph.add_edge(REFLECT, GENERATE)

app = graph.compile()
result = app.invoke([
    HumanMessage(content="write content on AI's impact on software?")
])

print(result)
