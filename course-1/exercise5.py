#ReAct Agents
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_community.agent_toolkits.load_tools import load_tools
import os
from dotenv import load_dotenv
load_dotenv()

# Create a ChatOpenAI object
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

# Define the tools to use for the agent
tools = load_tools(["wikipedia"]) # Load the Wikipedia tool

# Create a ReAct agent that uses the tools
agent = create_react_agent(llm,tools)

# Prompt the agent to answer the question
response = agent.invoke({"messages": [("human", "What is the capital of France?")]})
# Print the response
print(response)
