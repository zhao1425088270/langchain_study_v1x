from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.tools import tool

def print_hi():
    load_dotenv(override=True)
    model = init_chat_model(
        model = "deepseek-flash",     # 提供商:模型名
        temperature = 0.7,
    )
    response = model.invoke("用一句话解释什么是 Agent")
    print(response.content)                       # 模型生成的文本
    print(response.usage_metadata)                # token 统计（input/output/total）
    print(response.response_metadata)             # 模型名、结束原因等原始元数据
    # 在下面的代码行中使用断点来调试脚本。
    print(f'========================='*3)  # 按 F9 切换断点。

# 简单模拟2论对话
def print_hi22():
    load_dotenv(override=True)
    model = init_chat_model(
        model = "deepseek-flash",     # 提供商:模型名
        temperature = 0.7,
    )

    messages = [
        {"role": "system", "content": "你是一个专业的搜索架构师。"},
        {"role": "user", "content": "RAG 的召回阶段要注意什么？"},
    ]
    resp1 = model.invoke(messages)
    print(resp1.content)
    print(f'========================='*3)  # 按 F9 切换断点。


    # 把 AI 的回答追加进对话，形成多轮
    messages.append({"role": "assistant", "content": resp1.content})
    messages.append({"role": "user", "content": "那精排阶段呢？"})
    resp2 = model.invoke(messages)
    print(resp2.content)
    print(f'========================='*3)  # 按 F9 切换断点。

# 流式输出
def print_hi33():
    load_dotenv(override=True)
    model = init_chat_model(
        model = "deepseek-flash",     # 提供商:模型名
        temperature = 0.7,
    )
    for  chunk  in  model.stream("写一段 500 字的商品文案"):
        print(chunk.text, end="", flush=True)
    # 在下面的代码行中使用断点来调试脚本。
    print(f'========================='*3)  # 按 F9 切换断点。


@tool
def get_stock_price(symbol: str) -> str:
    """查询股票的实时价格。"""
    # 这里接你的行情 API
    print(f"\n>>> [工具被调用] symbol = {symbol!r}\n")  # 亲眼看模型传了啥
    return f"{symbol} 当前价格: 128.5 元"

# agent 初步使用
def print_hi44():
    from langchain.agents import create_agent
    from langchain.chat_models import init_chat_model

    load_dotenv(override=True)
    model = init_chat_model(
        model="deepseek-flash",  # 提供商:模型名
        temperature=0.7,
    )

    agent = create_agent(
        model = model,
        tools = [get_stock_price],
        system_prompt = "你是一个专业的金融助手，回答要简洁准确。",
    )

    response = agent.invoke({"messages": [{"role": "user", "content": "帮我查一下宁德时代的价格"}]})

    for  message  in  response["messages"]:
        print(f"[{message.type}]：", getattr(message, "tool_calls", "") or message.content)

    print(f'========================='*3)  # 按 F9 切换断点。
    
# 按装订区域中的绿色按钮以运行脚本。
if __name__ == '__main__':
    # print_hi()
    # print_hi22()
    # print_hi33()
    print_hi44()
