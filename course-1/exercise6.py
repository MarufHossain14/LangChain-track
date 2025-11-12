#Custom Tool Calls
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
import os
from dotenv import load_dotenv
load_dotenv()

# Create a ChatOpenAI object
llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

# Create a tool that retrieves customer information based on their name
# The tool is a function that takes a string and returns a string
@tool
def retrieve_customer_info(name: str) -> str:
    """Retrieve customer information based on their name."""
    #customer_info = customers[customers['name'] == name]
    #return customer_info.to_string()
    return "cool math names"

# Print the tool's arguments to check if the tool is working
print(retrieve_customer_info("Peak Performance Co."))
print(retrieve_customer_info.args)

# Create a ReAct agent that uses the tool
agent = create_react_agent(llm,[retrieve_customer_info])

# Prompt the agent to create a summary of the customer
# The input is a message from the user
# The output is a message from the agent
# The message is a tuple of the role and the content
messages = agent.invoke({"messages": [("human", "Create a summary of our customer: Peak Performance Co.")]})
# Print the last message from the agent
# Print the content of the last message
print(messages['messages'][-1].content)
