from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import initialize_agent,tools
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

search_tool=TavilySearchResults(search_depth="basic")

llm=ChatGroq(model="llama3-8b-8192")
Tool=[search_tool]
againt=initialize_agent(tools=Tool, llm=llm, agent="zero-shot-react-description",verbose=True)

result=againt.invoke("who is president of india")

print(result)


