"""
《LangChain系列之多 Agent 拆解》

产线要演进：
（1）现在的形态是单 Agent 加 MCP 注入，能力层已经打通，工具从货架网关按需拿。
（2）下一步想做的事是：把它拆成多个专家，各自带一块记忆。

听起来顺理成章。拆开之后每个专家只看自己那一摊，工具也少了，提示词也短了。方案画出来很漂亮。真要动手前，我先把账算了一遍。算完就停住了。
同一套合成工具，同一件业务请求，我量了两笔账。
（1）第一笔，一次请求只要动一个专家。 单 Agent 走 3 次模型调用，输入 3292 token。多 Agent 走 4 次调用，输入 1672 token。多 Agent 只要它的 51%。
（2）第二笔，一次请求要动三个专家。 单 Agent 一轮并发发 3 个工具调用，2 次调用、2232 token 就完事。多 Agent 串行转交，10 次调用、3601 token，涨到 161%。
同一个架构，两种任务，结论正好相反。差别只有一个：你的一次请求要动几个专家。


所以问题从来都不是「多 Agent 好不好」。它是**【「你的一次请求，要动几个专家」】**。
【多 Agent 不是能力升级，它是一种花隔离钱的手段】

一、多 Agent 到底买的是什么

先把一个误会拆掉。
拆成 4 个 Agent 之后，你可能期待模型变聪明了。事实是模型还是那个模型。每个专家手上的工具，本来就是原来那些工具的子集。提示词短了一点，选择少了一点，推理能力一点没长。

那多出来的是什么？
（1）第一件是【上下文隔离】。 订单专家不需要看到知识库的检索结果，报表专家也不需要看到退货政策的原文。让每个专家只看自己那一摊，它的判断就不会被隔壁的话题带偏。
（2）第二件是【权限隔离】。 一个 Agent 能改库，另一个只能读。这事在单 Agent 里做不到，因为工具是同一个模型手里的，模型只要愿意就能调。
（3）第三件是【失败域隔离】。 报表专家今天接口挂了，订单链路还能照常跑。单 Agent 里一处工具报错，整条推理都可能断在半路。

我把这三件和它不卖的东西放在一张表里：
【
多 Agent 卖什么                       多 Agent 不卖什么
上下文互不污染                          更聪明的模型
权限物理可分                           更低的 token 成本
失败域互相隔开                         更少的调试工作
每个专家的提示词更短                    更少的模型调用次数
职责边界写在图里，而不是写在提示词里       免掉记忆归属的麻烦
】

最后一格值得单独说一句。很多人以为拆开之后事情变简单了，实际上多 Agent 会新增一个单 Agent 里不存在的问题：记忆放在哪。

判断标准收窄。它只有一句话：**【你有没有必须隔离的东西】**。



二、先说清楚：默认情况下，它并不隔离
这里有个反直觉的地方，很多人以为「把 Agent 拆开」这个动作本身就带来了隔离。【实测下来，LangGraph 默认并不给你隔离】。

我写了一个记录型的假模型，它会把每次收到多少条消息、什么角色，全记下来。然后用它搭最简单的场景：父图里嵌一个子 Agent，父图先攒了 24 条历史消息。
【
    from langchain.agents import create_agent
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from typing_extensions import TypedDict
    from typing import Annotated


    class State(TypedDict):
    messages: Annotated[list, add_messages]


    sub = create_agent(model=spy, tools=[], system_prompt="你是订单专家。")

    g = StateGraph(State)
    g.add_node("sub", sub) # 子 Agent 直接当节点
    g.add_edge(START, "sub")
    g.add_edge("sub", END)
    app = g.compile()

    app.invoke({"messages": history + [HumanMessage(content=TASK)]})
】

跑完看记录：
>> 父图历史：24 条消息，1984 字符 = 612 token
>> 子 Agent 第一次调用看到 26 条消息
>> 第一次调用的输入 = 647 token
>> 其中历史占比 = 94.6%

子 Agent 收到了父图已有的全部消息，包括那 1 条 system 和 24 条历史。它的回复也会回灌进父图的 state["messages"]
（在这个姿势下，多 Agent 只是把「同一个大上下文」切成了几次请求。一分钱没省，一点没隔离。）。


那真正隔离要怎么做？3 种手段：
（1）【用 `Send` 只传挑出来的那几样】。Send("worker", {"task": ...}) 送到 worker 节点的是一个全新的 payload，父图的历史一概进不去。
>> worker 第一次调用看到 2 条消息（system + 任务）
>> 输入 = 35 token
>> 对比默认姿势：647 → 35，省下 95%同一条任务，647 token 变成 35 token。省掉的 612 token 全是父图那份跟本次任务无关的历史。

（2）【给子图声明自己的 state schema】。这个手段有用，但只【挡得住名字不同的键】
>> 子图实际收到的 state 键 = ['messages']
>> 子图收到的 messages 条数 = 25
>> 父图的 query 有没有进去：False

父图里的 query 因为子图没声明，被挡住了。可是 messages 这个名字两边都有，于是整段历史照样进了子图。
这是个很容易踩的坑。你以为声明了独立 schema 就隔离干净了，其实【只要键名撞上，数据就一路畅通】。

（3）【控制回传量】。隔离是双向的。子 Agent 收到了什么要管，它交回什么也要管。


一句话收口：【在 LangGraph 里，隔离不是拆出来的，是自己写出来的。】
顺手说一下为什么会这样。
子 Agent 作为节点嵌进父图时，它的输入 state 是从父图的 channel 里取的。
两边名字一样的键就直接对上，父图有 messages，子图也认 messages，于是整段历史顺着这个名字流了过去。
名字不一样的键，子图的 schema 里没有位置，就停在外面。
这不是设计缺陷，是子图的默认语义。
【图嵌图的目的是复用，不是隔离。 想要隔离，就得在数据交接的地方动手】。



三、自己画：Command 与 Send 两条路（预制件装不下的场景，得自己画。原语其实只有两个）
（1）【交接：Command】
【
    from langgraph.types import Command
    def order_agent(state):
        ...
        return Command(
            goto="kb_agent",                    # 控制流交给谁
            update={"messages": [...]},         # 顺手更新什么状态
            graph=Command.PARENT,               # 往父图跳
        )
】

graph=Command.PARENT 是给「我在子图里、要往父图跳」这个场景用的。实测 Command.PARENT 的值就是一个普通字符串
Command 是 dataclass，不是 pydantic 模型。它的字段有 graph、update、goto、resume。

**【Command 改的是「控制流去哪」，Send 改的是「这一份活派给谁、带什么数据」】**

（2）【并行分发：Send】Send 的用法不复杂，但它有个位置上的硬要求。
【
    from langgraph.types import Send
    # 正确：从条件边返回
    def dispatch(state):
        return [Send("worker", {"seed": "A"}),
                Send("worker", {"seed": "B"}),
                Send("worker", {"seed": "C"})]
    g.add_conditional_edges("dispatch", dispatch, ["worker"])

    # 错误：写在普通节点里
    def fan_out(state):
        return [Send("worker", {"seed": "A"})]     # 直接抛错
    g.add_node("fan_out", fan_out)
】




四、**【记忆放在哪：多 Agent 之后，位置变了】**
store 是一个很简单的东西：一个共享的记忆库，按 namespace 隔离用户。【多 Agent 之后，它变成了一个需要做决定的问题】。

我先说三件事，都是实测出来的。
（1）第一件，【父图的 `store` 会自动透传进子 Agent】。 子 Agent 里的工具用 get_store() 就能拿到父图编译时传进去的那个 store。哪怕专家是在 Send 扇出去的并行分支里跑的，也拿得到。
【
    @tool
    def save_note(key: str, value: str) -> str:
        # 把一条记忆写进长期记忆库。
        st = get_store()
        if st is None:
            return "store 是 None"
        st.put(("probe", "u1"), key, {"value": value})
        return f"已写入 {key}"
】

（2）第二件，【子 Agent 自己带一个 store，在父图里不生效】。 create_agent 确实有 store 参数，我本来以为这就是「一个专家一个 store」的官方做法。
实测三次，结论是反的。

场景                                  工具里摸到的 store
父带 store，子 Agent 也带自己的          【父的生效，子自己的空的】
父不带 store，子 Agent 自己带           【`store=None`，一个都没有】
子 Agent 不嵌父图、独立运行               自己带的那个生效

【只要专家是被父图当节点调起来的，store 就由父图说了算】。 想让每个专家各拿一个独立 store，得走别的路，比如让专家作为独立服务单独部署。

（3）第三件，【检查点会自动分家】。 父图的 saver 会给每个子 Agent 开一个自己的 namespace，子 Agent 自己带不带 checkpointer 都一样。



**【
总结这三件事合起来，把选项收窄了。多 Agent 的记忆归属实际只有两种做法。
        做法         怎么实现                                好处                       代价
（1）共享一个 store   父图传 store，各专家用 namespace 区分     同一个用户跨专家有连续认知      namespace 设计错了会串味，权限也难分
（2）主管持有，按需注入 专家无状态，主管读写记忆后写进 payload      最可控，记忆入口唯一          最贵，每次都要主管做一次记忆读写
】**
【共享 store】 里放的是那些「跨专家必须一致」的东西：用户身份、会员等级、偏好语言、历史订单归属。这些一旦不一致，用户立刻能感觉出问题。
【各自持有的】是各专家的专业上下文：订单专家记住这个人常买什么品类，知识专家记住他问过哪类政策问题。这两块互相冲突也没关系，因为它们本来就不该混着用。
【最要小心的是「用户偏好」这一类】。 如果订单专家和知识专家各记了一份这个人喜欢什么，第一次出现冲突的时候，你可能都不知道该信谁。




五、**【什么时候不该上多 Agent】**
三个问题，任何一问答不出「是」，就先别拆。
（1）【第一问，有没有必须隔开的上下文？】不同职责看到的东西，本来就该不一样吗？如果所有专家都需要看同一份完整对话，那拆开只会让大家都不完整。
（2）【第二问，有没有必须分开的权限？】 一个能改库、一个只能读，这个要求能不能用工具层面的校验实现？如果能，就不必为它拆 Agent。
（3）【第三问，有没有必须独立的失败域？】 一个专家挂了，整条链路能不能容忍一起挂？

再拆掉三种最常见的「以为需要多 Agent」。

你以为的问题                        真正的问题是              该用的手段
工具太多，7000 个管不动              工具规模化               货架网关，按需可见（见《MCP 与 Skills 接入》）
规则太多，一个人格装不下所有章法        过程知识的组织            Skills，按需读取（同上）
步骤太多，怕一个 Agent 走不完         流程编排                 子图与条件边（见《LangGraph 进阶》）
上下文太长，塞不下                   消息历史治理              裁剪、删除、摘要三招（见《Agent 的记忆》）
两类信息不该互相看见	             真正的隔离需求	         多 Agent

最后一行才是多 Agent 的入场券，前面四行都有更便宜的解法。
** 【多 Agent 是为隔离付钱，不是为了看起来专业。】**



六、【收尾总结】
最后给两张清单。

【拆之前，先做完这 4 件事】：
1. 算清你的一次请求平均要动几个专家。宽任务占多数的话，先别拆
2. 确认要隔离的到底是什么。说不出具体的两项，先别拆
3. 想清楚记忆放哪。共享还是主管持有，这个决定要写在架构图里
4. 给失败兜底。recursion_limit 要给一个明确的值，别用默认

【拆之后，守住这 4 条】：
1. 转交工具的 description 必须自己写。官方默认的 Ask agent 'xxx' for help 里没有判断信息
2. 转交链路要防环。计数守卫加循环检测，别指望 destinations
3. 回传量要控。output_mode 是官方给的旋钮，默认值未必适合你
4. trace 要能一眼看出穿了哪几个 Agent。做不到这一点，多 Agent 的调试成本会翻倍

答案不在「多 Agent 先不先进」，在你手上有没有必须隔开的东西。
如果三问答不出「是」，就先别拆。不是不能拆，是没必要为一份你用不上的隔离，付一笔收不回来的钱。

"""

# 输出侧：让 AI 稳定吐 JSON
def print_hi():

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()