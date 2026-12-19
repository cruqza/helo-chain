from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3.5:0.8b"


@tool
def get_product_price(product: str) -> float:
    """Look up the price of the product from the catalog"""
    print(f"  >>>>> Executing get_product_price(product='{product}')")
    prices = {"laptop": 19000.00, "headphones": 1000.00,
              "subwoofer": 23000.00, "piano": 199390.99}
    price = prices.get(product.strip().lower())
    if price is None:
        return f"Error: product '{product}' not found in catalog"
    return price


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the discounted price.
    Available tiers: bronze, silver, gold"""
    print(f"  >>>>> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 20}
    discount = discount_percentages.get(discount_tier.strip().lower(), 0)
    return round(price * (1 - discount / 100), 2)


SYSTEM_PROMPT = (
    "You are a helpful shopping assistant. "
    "You have access to a product catalog tool and a discount tool.\n\n"
    "STRICT RULES - you must follow these exactly:\n"
    "1. NEVER guess or assume any product price. "
    "You MUST call get_product_price first to get the real price.\n"
    "2. Only call apply_discount AFTER you have received a price from "
    "get_product_price. Pass the exact price returned by get_product_price. "
    "Do NOT pass a made-up number.\n"
    "3. NEVER calculate discounts yourself using math. "
    "Always use the apply_discount tool.\n"
    "4. If the user does not specify a discount tier, "
    "ask them which tier to use. Do NOT assume one.\n"
)


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(model=MODEL, model_provider="ollama")
    # llm = ChatGoogleGenerativeAI(model=MODEL, max_retries=6)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 70)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # No tool calls means this is the final answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.text}")
            return ai_message.text

        # Process only the first tool call, one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call["id"]

        print(f"  [Tool Selected] '{tool_name}' with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)
        print(f"  [Tool Result] {observation}")

        # Feed the result back so the model can see it
        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("\nStopped: reached MAX_ITERATIONS without a final answer.")
    return None


if __name__ == "__main__":
    print()
    result = run_agent("What is the price of a laptop after applying gold discount?")