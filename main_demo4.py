"""LangChain系列之LangGraph 实战：把 Agent 循环亲手画出来"""


from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from dotenv import load_dotenv





"""
判断一个系统是不是真 Agent，业界常看 5 个能力：
1、理解用户问题、
2、拆解任务、
3、判断何时需要工具、
4、选出正确工具、
5、利用工具结果生成回答并推进任务。
前面 4 个能力，一次模型调用就能完成大半。真正的分水岭在第 5 个，推进任务。模型回答一次就停了。想推进任务，就得让组件协作起来，一圈一圈转



单次模型调用只能做一件事。问它天气，它要么直接给答案，要么返回一个工具调用请求。想完成"查天气再决定要不要带伞"，一次推理做不到，模型必须来回多轮。
这个模式有个名字，叫 ReAct（思考，行动，观察结果，再思考，直到得出最终答案）。

问题在于，【多轮推理会产生中间状态】
上一轮的工具结果要传给下一轮，调了几次工具要数得清，什么时候该停要有个判断。这些状态散落在代码里，就是一团乱麻。
【LangGraph 的答案是把状态显式建模。消息列表、工具结果、循环次数，全部放进一个 State 对象里，图的每个节点读写它，状态流转一目了然。】

"""



"""
【LangGraph:三件套：State、Node、Edge】
1、 State：全图共享的状态
State 是一个类型化字典，定义图上所有节点能读能写的数据结构。最常见的 Agent 状态就是消息列表（有个关键细节：Annotated[list, add_messages]）：
【
    from typing import Annotated, TypedDict
    from langgraph.graph.message import add_messages
    
    
    class AgentState(TypedDict):
        # step_count： int
        messages: Annotated[list, add_messages]
】
有个关键细节：Annotated[list, add_messages]：
（1）如果只写 list，每个节点返回新列表会直接覆盖旧值。
（2）【加上 add_messages 这个 reducer，LangGraph 会把新消息追加到旧列表后面，而不是替换。】消息历史能跨节点累积，靠的就是这个注解。

State 里的字段可以自己加：
（1）加一个 step_count 记录循环轮数，
（2）加一个 retry_count 记录工具重试次数，
（3）加一个 user_approved 标记人工审核是否通过。
字段越多，图的治理能力越强，条件边里就能按这些字段做路由，后面画 Agent 时会看到 tool_calls 这个字段怎么当路由依据。

2、 Node：干活的普通函数
边把节点连起来。普通边表示必然走向，条件边表示按 State 内容分叉：
【
    graph.add_edge(START, "model")          # 普通边：入口必到 model
    graph.add_conditional_edges("model", judge)  # 条件边：model 之后看 judge 结果
】

把三件套放进一个最小例子，一个自增计数器：
【
    from langgraph.graph import END, START, StateGraph
    
    class CounterState(TypedDict):
        count: int
    
    def increment(state: CounterState) -> dict:
        return {"count": state["count"] + 1}
    
    def should_continue(state: CounterState) -> str:
        return"increment"if state["count"] < 3else END
    
    graph = StateGraph(CounterState)#State
    graph.add_node("increment", increment) #Node
    
    graph.add_edge(START, "increment") #Edge
    graph.add_conditional_edges("increment", should_continue,{"increment": "increment", END: END})#Edge
】
一个循环就画出来了。count 从 0 加到 3，条件边放行，图走到 END。

3、
"""


from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


# 我准备一个天气工具，模型负责决策，工具负责执行：
@tool
def get_weather(city: str) -> str:
   """查询指定城市的当前天气。"""
   return f"{city}：晴，26 度"


tools = [get_weather]
model = init_chat_model("gpt-4o-mini", temperature=0).bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 【模型节点】 模型节点做的事情很纯粹，把消息列表交给模型，把返回结果追加进 State(模型这次返回的，可能是普通回答，也可能是带 tool_calls 的请求。它自己不知道下一步该干嘛，决定权在边。)：
def call_model(state: AgentState) -> dict:
    response = model.invoke(state["messages"])
    return {"messages": [response]}

# 【条件边】 看最后一条消息有没有 tool_calls。有，就去工具节点；没有，说明模型认为不需要外部能力，直接结束：
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    return"tools"if last_message.tool_calls else END


def print_hi22():
    graph = StateGraph(AgentState)
    # 【工具节点】工具的执行逻辑完全不用自己写。
    # 1、LangGraph 预置了 ToolNode，你只需要告诉它有哪些工具
    # 2、工具节点跑完后，把 ToolMessage 追加进消息列表，边又把控制权交回 model。一个闭环成型。
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))


    graph.add_edge(START, "model")


    graph.add_conditional_edges("model", should_continue,{"tools": "tools", END: END})
    graph.add_edge("tools", "model")

    """
    # 【记忆】对话 Agent 天然无状态，第二轮提问时它已经忘了第一轮。解决办法在 compile 时传入 checkpointer：
    from langgraph.checkpoint.memory import InMemorySaver
    
    checkpointer = InMemorySaver()
    agent = graph.compile(checkpointer=checkpointer)
    
    # 调用时带上 thread_id，同一个会话的消息历史就会自动累积：
    config = {"configurable": {"thread_id": "session-001"}}
    agent.invoke({"messages": [{"role": "user", "content": "我叫阿伦"}]}, config)
    agent.invoke({"messages": [{"role": "user", "content": "我叫什么？"}]}, config)
    # 第二问能答出：你叫阿伦
    """




    agent = graph.compile()

    # 编译后 invoke 一次，看消息链怎么演变：
    result = agent.invoke({"messages": [{"role": "user", "content": "上海天气怎么样？"}]})

    for m in result["messages"]:
        print(f"{m.type}: {m.content or m.tool_calls}")

    # ToolNode 内部做的事值得拆开看。
    # （1）它拿到 AIMessage 里的 tool_calls，按工具名找到函数，把 args 传进去执行，
    # （2）再把返回结果包成 ToolMessage 追加回消息列表。你之前手工写的那段"调函数、拼结果、回传"的代码，ToolNode 全替你干了。
    # 一个工具往往不够用。
    # （1）一次复杂请求里，模型可能同时要查上海和北京的天气。
    # （2）这时 AIMessage 里会带两个 tool_calls，ToolNode 会逐个执行，把两条 ToolMessage 一次性追加回去
    # （3）【图天然支持并行工具调用】

    # 张图常见的坑有三个，写代码时提前避开。
    # （1）第一个坑是忘了 bind_tools。模型没绑定工具，永远不会输出 tool_calls，条件边永远走 END，Agent 退化成普通对话，工具白挂。
    # （2）第二个坑是条件边映射表写错。add_conditional_edges 的第二个参数返回的是节点名，映射表要把每个返回值对应到真实节点。返回了图里不存在的名字，运行时报错直接抛出来。
    # （3）第三个坑是工具节点忘了连回模型。tools 执行完没有边回 model，图走到工具节点就断了，结果没人消费。
    #
    # 多轮任务会在这张图上转好几圈。
    # 模型先查 A 再查 B，条件边就带着它走两轮。转的每一圈都意味着一轮模型调用，都要计费。
    # （1）这意味着一个隐患：如果模型陷入反复请求工具的循环，图的终止条件永远不满足，token 就会一直烧。
    # （2）reate_agent 里你能用中间件限制最大轮数，自己画图时这个保险丝要自己加。计数器例子里的 count < 3 条件，就是你给循环加的第一道护栏，思路完全一样。
    # 这就是 create_agent 内部每天在做的事。循环终止的条件只有一条，某次模型输出不再携带 tool_calls。

    # 单 Agent 场景 create_agent 够用，图一旦需要定制控制流，马上切到 StateGraph。两者是互补关系，不存在谁取代谁。
    # 这里补一句中间件的位置。create_agent 的 middleware 参数，本质就是挂在图上的拦截器，能看能改每轮消息流。比如 ModelCallLimitMiddleware 限制最大调用轮数，等于给循环上了保险丝。





def print_hi():
    load_dotenv(override=True)
    model = init_chat_model(
        model="deepseek-flash",  # 提供商:模型名
        temperature=0.7,
    )
    agent = create_agent(model=model)
    print(type(agent)) # <class 'langgraph.graph.state.CompiledStateGraph'>
    print(f'=========================' * 3)


    
if __name__ == '__main__':
    print_hi()