"""
Agent 的"记忆"是搭出来的，由三样东西拼成。state 装消息，checkpointer 负责存档，thread_id 决定存哪条线。


一、动手之前先分类。
认知科学里有个挺有名的分类框架，叫 CoALA，把记忆分成三类。这套分法搬到 Agent 上一样好使，因为它逼你先回答一个问题：这条信息属于哪一类？
(1)【语义记忆（semantic）】：关于用户的事实与偏好。名字、公司、系统偏好、技术栈、说话喜欢听结论还是听推导。
(2)【情景记忆（episodic）】：发生过的事。上周排查过一次检索延迟，用的是火焰图，最后定位到慢查询。
(3)【程序性记忆（procedural）】：规则与方法。提交代码前必须先跑一遍测试，回复客户时不要用感叹号。

我习惯用三样东西类比它们：档案卡、工作日志、操作规程。
三类的差别不只是内容，取用方式也不一样：
类型        类比                    典型内容                             什么时候用得上
语义记忆    档案卡                 用户偏好 macOS、结论先行、Python 后端    每次对话开场就该加载
情景记忆    工作日志               上次排查延迟用了火焰图                   话题相似时按需召回
程序性记忆  操作规程               部署前必跑回归、回复不用感叹号             进入对应流程时注入

判断归属有个简单的口径：把这句话改写成「用户是 X」，
（1）语义记忆；改写成「用户做过 X」，
（2）情景记忆；改写成「以后遇到 X 都做 Y」，
（3）程序性记忆。

二、【在 Agent 里怎么用上：两种接入姿势】 LangGraph 1.x 里，节点函数、工具函数、中间件都能拿到 store，但拿到的方式有区别，这里有个必须记住的细节。
（1）【节点函数里注入的是 Runtime，工具函数里注入的是 ToolRuntime。】
（2）姿势一，把记忆做成工具，让模型自己决定什么时候记、什么时候查：
【
    from langgraph.prebuilt import ToolRuntime # 工具里用这个
    from langchain_core.tools import tool

    @tool
    def recall_memory(query: str, runtime: ToolRuntime[AgentContext]) -> str:
        # 检索当前用户的长期记忆。用户提到"我之前说过""我的偏好"时调用。
         user_id = runtime.context.user_id
         memories = memory.recall(user_id, query, k=5)
         return "；".join(m.content for m in memories) if memories else "没有检索到相关记忆。"

    @tool
    def save_memory(content: str, runtime: ToolRuntime[AgentContext]) -> str:
        # 把一条关于用户的稳定信息写入长期记忆。
        report = memory.remember(runtime.context.user_id, content)
        return f"已写入长期记忆：{report.summary()}"
】
(3)姿势二，在流程里固定写入。它不看模型脸色，该落的一定落得下:
【
    @before_model
    def load_profile(state, runtime):
        # 前置钩子：把用户档案加载进上下文。
        if runtime.store is None:
            return None
        hits = runtime.store.search(("users", "alice", "memories"), query="用户偏好")
        if hits:
            profile = "；".join(h["content"] for h in [i.value for i in hits])
            return {"messages": [SystemMessage(f"关于这位用户：{profile}")]}
        return None

    @after_model
    def write_back(state, runtime):
        # 后置钩子：把这一轮用户说的话固定写一次。
        if runtime.store is None:
            return None
        runtime.store.put(("users", "alice", "memories"), new_id(),
                          {"content": f"用户说过：{last_user_text(state)}", "type": "episodic"})
        return None
    agent = create_agent(model, store=store, middleware=[load_profile, write_back])
】

三、记忆什么时候写：热路径还是后台（写入时机是个容易被忽略、但直接影响体验的问题。）
（1）【放在热路径】上，也就是主流程里同步写，好处是立刻生效，代价是给每次对话增加了延迟，尤其是记忆抽取要调模型的时候，几百毫秒到一两秒都可能。
（2）【放后台异步】写，主流程不受影响，代价是有一段时间窗口，刚说的话还不能立刻用上。
建议（按内容分）：
（3）用户明确交代的偏好和账号资料走热路径，这类信息量小、写入快，而且用户说完马上就想看到效果。
（4）对话摘要、经验沉淀这类批量且耗时的动作丢后台，晚几分钟没人在意。


** 四、【何时忘】别只增不减：记忆的治理（记忆库会膨胀。三个月后，你会发现召回质量在下降）**
（1）【重要性评分】给每条记忆打分，决定权重
（2）【时间衰减】让老记忆慢慢降权；
（3）【容量上限】给单用户记忆数设个天花板，超了就淘汰。
最终排序可以按这三项加权合成：
【
    def score(relevance: float, age_days: float, importance: float) -> float:
        # 相关性 x 时间衰减 x 重要性，三路合成最终得分。
        decay = 0.5 ** (age_days / 30)      # 30 天衰减一半
        return relevance * decay * (0.5 + importance)
】
相关性来自检索相似度，时间衰减按半衰期算，重要性是写入时估的值（用户明确说「记住」的给高分，随口提到的给低分）。

** （4）遗忘三种策略：**
    <1>【按重要性淘汰适合清理低价值数据】：低于某个阈值、且很久没被访问过的，直接删。例如：重要性 0.1 的「用户随口问过今天天气怎么样」
    <2>【按时间淘汰适合有时效性的记忆】，三个月前的临时排期、上个月的活动安排，过期就没价值。
    <3>【按容量淘汰是兜底】 前面两种策略下还超上限，就按综合得分从低到高腾位置。

** （5）比遗忘更值钱的，是整合。**
用户跟你聊了 3 次检索延迟的排查，每次都留了一条情景记忆。下次他再提这个话题，你要把 3 条碎片的原文全塞进去吗？那不如把它们压成一条结论。
【
    我的 demo 跑出来是这样：
    --- 整合前的经历条目
        [episodic  ] 上次排查检索延迟用了火焰图
        [episodic  ] 上次排查检索延迟最后发现是缓存穿透
        [episodic  ] 上次排查检索延迟调了批量大小就好了
    --- 执行整合
        生成结论：用户在「排查检索延迟」这类问题上已积累 3 次处理经验
        来源条数：3 条原始经历已标记失效
】
3 条变成 1 条，而且这条的抽象层级更高，更容易泛化到新问题。这就是情景记忆升级成语义记忆的过程，认知科学里叫巩固，工程上叫整合。
关键是「标记失效」而不是删除。原始经历留在库里，需要追溯细节的时候还能翻出来，只是不再参与日常检索。


五、记忆模块（存、取、冲突合并、遗忘）什么时候该自己造，什么时候采用开源
以下三条都成立，直接用现成的：
需求是通用个性化，不需要特殊规则；团队没有向量库与图数据库的运维能力；数据可以完整自托管，不需要额外隔离。
反过来，下面三条只要中一条，就值得认真考虑自建。
（1）第一条，【写入策略与业务强绑】。
哪些字段能记、哪些要脱敏、谁能读谁能写，这些规则长在你的业务里。
举个具体的：客服场景下，用户的身份证号绝对不能进记忆库；订单金额可以记但要按权限分级。这种规则用开源库的配置去表达，往往比直接写代码还费劲，改起来更麻烦。

（2）第二条，【你已经有检索基础设施】。
这一点对做过 RAG 的团队特别实际。向量库已经有了，嵌入模型已经在跑，分片、索引、监控、扩容方案都验证过了。
这时候再引入一套记忆专用的向量存储，等于双份运维、双份成本，还得接受两份数据可能不一致的风险。

（3）第三条，【隔离边界要对齐账号体系】。
记忆的 namespace 怎么切，最好跟你现有的权限模型一致。
多租户、多 Agent、多业务域，如果切法跟账号体系对不上，迟早会出现越权读取或者该隔离的没隔离。
用第三方的抽象去迁就，边界就不在你手上了。
"""

# 输出侧：让 AI 稳定吐 JSON
def print_hi():

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()