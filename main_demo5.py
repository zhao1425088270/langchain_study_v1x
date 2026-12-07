""" 一个完整的高危操作审核流，核心 20 行出头 """

"""
0、LangGraph 的答案叫 interrupt。它能在图的执行中途按下暂停键，把控制权交还给人类。最实用的位置是工具内部。执行危险操作前
【
    from langchain_core.tools import tool
    from langgraph.types import interrupt
    
    @tool
    def push_config(change: str) -> str:
        # 把配置变更推到线上环境。危险操作，需人工放行。
        approval = interrupt({
              "action": "push_config",
              "change": change,
              "question": "确认推到生产？回复 yes 放行",
        })
         if approval == "yes":
             return f"已推送：{change}"
         return "人工驳回，未执行"
】
interrupt 接收一个 dict，内容随便写，它就是给人类看的审批单。图在这里挂起，进程可以退出


1、人审完怎么续？用 Command：
【
    from langgraph.types import Command
    
    graph.invoke(
        Command(resume="yes"),
        config={"configurable": {"thread_id": "ops-001"}},
    )
】
"""


from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

@tool
def exec_change(cmd: str) -> str:
    """执行一条运维变更指令"""
    ok = interrupt({"cmd": cmd, "question": "放行这条指令？"})
    if ok != "yes":
        return"已驳回"
    if "rm "in cmd:  # 模拟执行出事
        raise RuntimeError("误伤生产目录")
    return f"已执行：{cmd}"

def call_model(state: MessagesState):
    return {"messages": [model_with_tools.invoke(state["messages"])]}



# 输出侧：让 AI 稳定吐 JSON
def print_hi():
    builder = StateGraph(MessagesState)
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode([exec_change]))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")


    graph = builder.compile(checkpointer=InMemorySaver())
    """
    上篇我们加过一行 InMemorySaver，那时它只是测试件：【状态存在内存里，进程一重启就全丢】
    端只是把"存哪里"换掉，interrupt、恢复、时间旅行的用法一行不变。
    【
        from langgraph.checkpoint.sqlite import SqliteSaver
    
        with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
            graph = builder.compile(checkpointer=checkpointer)
    】
    
    升级到 Postgres 也只换两行，先装包 pip install langgraph-checkpoint-postgres：
    【
        from langgraph.checkpoint.postgres import PostgresSaver
    
        with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
            checkpointer.setup()  # 首次运行建表
            graph = builder.compile(checkpointer=checkpointer)
    】
    
    应用是 asyncio 写的，对应换 AsyncSqliteSaver 与 AsyncPostgresSaver，API 同形，方法前加 await 即可
    """


    cfg = {"configurable": {"thread_id": "ops-demo"}}
    graph.invoke({"messages": [("user", "清理 /data/tmp 下的旧日志")]}, cfg)
    # 图在 interrupt 处挂起，等人审

    graph.invoke(Command(resume="yes"), cfg)
    # 放行，执行出错，但每一步状态已存档

    history = list(graph.get_state_history(cfg))
    fixed = graph.update_state(
        history[2].config,
        {"messages": [("user", "改用归档脚本清理，别直接删")]},
    )
    graph.invoke(None, fixed)  # 回到出错前，换安全方案重跑

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()