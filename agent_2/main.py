from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch



tavily_search = TavilySearch(max_results=1)


llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")
tools = [tavily_search]
agent = create_agent(model=llm,tools=tools)



def main():
    result = agent.invoke({"messages":[HumanMessage(content="What is the wethear in Tokyo")]})
    print(result["messages"][-1].text)



if __name__ == "__main__":
    main()
