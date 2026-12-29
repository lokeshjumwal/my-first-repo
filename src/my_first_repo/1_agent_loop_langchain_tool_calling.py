from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable
load_dotenv()

MAX_ITERATIONS = 10
MODEL="qwen4:35b-a3b"

@tool
def get_product_price (productCode : str) -> float:
    """Look up the price for the product in the catalog"""
    print(f"Executing get_product_price for {productCode}")
    prices = {"laptop":40000, "keyboard":2000, "mouse":1000}
    return prices.get(productCode,0)

@tool
def apply_discount (price : float, discount_tier:str) -> float:
    """Apply a discount tier to a price and return the final price. Available tiers : Gold, Silver and Bronze."""

    print(f"Executing apply_discount price= {price} discount_tier={discount_tier}")
    discount_percentages={"Gold":25, "Silver":12,"Bronze":5}
    discount = discount_percentages.get(discount_tier,0)
    return round(price*(1-discount/100),2)

@traceable(name="Langchain agent loop")
def run_agent(question : str):
    tools=[get_product_price,apply_discount]
    tools_dict = {t.name: t for t in tools}
    llm = init_chat_model(f"ollama:{MODEL}",temperature=0)
    llm_tools = llm.bind_tools(tools)
    messages=[SystemMessage(
        content="You are a helpful shopping assistant."
        "You have access to a product catalog tool"
        "and a discount tool.\n\n"
        "STRICT RULES: You must follow these exactly:\n"
        "1. Never assume a price of the product. Always use the tools get_product_price."
        "2. Only call apply_discounts after you have received a price from get_product_price. Pass the exact price."
    ),HumanMessage(content=question)]
    for iteration in range(1,MAX_ITERATIONS+1):
        print(f" --- Iteration number : {iteration}")
        ai_message = llm_tools.invoke(messages)
        if not ai_message.tool_calls:
            print(f"\n Final anser is : {ai_message.content}")
            return ai_message.content
        first_tool_call = ai_message.tool_calls[0]
        first_tool_call_name = first_tool_call.get("name")
        first_tool_call_id = first_tool_call.get("id")
        first_tool_call_args = first_tool_call.get("args",{})
        print(f"Tool used {first_tool_call_name} with arguments {first_tool_call_args}")

        tool_to_use = tools_dict.get(first_tool_call_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {first_tool_call_name} is not found")
        observation = tool_to_use.invoke(first_tool_call_args)
        print(f" Tool result is {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=first_tool_call_id))

    print("ERROR: Max iterations reached")
    return None


def main():
    print("Hello, world!")
    result = run_agent("What is the price of the laptop after applying a gold discount")
    print(f" Final result from agent is {result}")


if __name__ == "__main__":
    main()
