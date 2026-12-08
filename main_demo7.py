"""
《LangChain系列之MCP 与 Skills 接入：工具怎么接，章法怎么给》（ MCP 管能力，Skills 管章法。）

Claude API 的文档里写得很直白：【工具数量超过 30 到 50 个之后，模型选错的概率显著上升】。工具再多，也只是「能做什么」。至于「这件事该怎么做」，工具本身不会告诉你。
MCP 官方在客户端实践指南里给了一条判据：【工具定义 token总量 占到窗口的 1% 到 5%，就该换成渐进式发现】。
Anthropic 给出一组对照。58 个工具全量摆在模型面前时，Opus 4 选对的概率是 49%。【改成按需检索之后】，同样的模型，准确率到了 74%。窗口里少掉的是选项，涨上来的是判断力。


一、MCP 是什么：一个协议，替掉 N 套适配。（ MCP 把「工具」从代码里的一个【函数】，变成一个【可以被发现的协议对象】。）

（1）协议本身给了三样东西：

原语          是什么             谁发起
tools        能调用的动作      模型决定何时调用
resources   能读的数据         客户端按需拉取
prompts     预设好的指令模板    用户或客户端选用

（2）那什么时候不用MCP，直接写 `@tool` 更省事？
场景                          选择              原因
同进程内的几个纯函数          直接 @tool        少一层进程通信，调试也简单
跨团队、跨语言的服务          MCP             对方不用装你的 Python 环境
已经有 REST 接口的服务       MCP             把接口包一层，比让每个客户端各接一遍划算
本地开发调试用的小工具        @tool	          起 server 的开销不值当
要给多个 Agent 共用         MCP             一份 server，多个客户端

分界线在「复用范围」。【只服务一个 Agent 的一个场景，函数就够了】。【要被两个以上的消费方用到，包 MCP 才开始划算】。



二、MCP 接入
（1）【姿势一：三行拿到工具】
LangChain 侧走 langchain-mcp-adapters。最省事的写法是这样：
【
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({
        "order": {
            "command": "python",
            "args": ["servers/order_server.py"],
            "transport": "stdio",
        },
    })
    tools = await client.get_tools()
】
get_tools() 一回来，server 那边的 3 个函数就变成了 3 个 StructuredTool，可以直接交给 create_agent。

（2）【接入姿势二：会话复用】，与上线前要处理的四件事（姿势一 有个隐含代价，官方文档写得很清楚：【每一次工具调用都会新建一个会话】。）
【姿势一：查一次订单，起一个进程。再查一次，再起一个】。无状态的服务这么干没问题。【碰到有状态的 server 就麻烦了。浏览器会话、数据库连接、登录态，这些都得活在同一个会话里】。
换姿势二（进到会话内部，工具在这个会话里加载，调用也在这个会话里发生。）：
【
    async with client.session("order") as session:
         tools = await load_mcp_tools(session)
         result = await tools[0].ainvoke({"order_no": "SO20260912001", "tenant_id": "t-acme"})
】


** 三、【MCP 接入姿势定了，接下来四件事是上线前绕不过去的。】 **
（1）【鉴权】。（ headers 只对 http 和 sse 有效。   stdio 走的是一条管道，没有 header 这个概念。）

本地 stdio server 要拿凭据，走环境变量：
【
    {
      "command": "python",
      "args": ["servers/order_server.py"],
      "transport": "stdio",
      "env": {"ORDER_API_TOKEN": os.environ["ORDER_API_TOKEN"]},
    }
】

（2）【工具重名】。（接了 5 个 server，其中 3 个都有个叫 search 的工具。后加载的会覆盖先加载的，而且不留任何提示。）
官方参数叫 【tool_name_prefix】，给每个 server 的工具加前缀。这件事建议默认打开，别等出事再补。

（3）【错误】。（MCP 把两类错误分得很清楚）
    <1>“工具执行失败”：会以 isError=True 的结果返回，作为 ToolMessage 回到模型手里，模型看到错误可以自己调整再来一次。
    <2>“协议层失败”：连接断了、初始化失败，这类该崩就崩，硬扛没有意义。
客户端上有 【handle_tool_errors 开关】，用来决定执行错误怎么落地。

（4）【超时与重试】。（第三方 server 的响应时间不归你管。LangChain 侧给了两个中间件兜底）
    <1>“ToolRetryMiddleware 管重试”。
    <2>“ToolErrorMiddleware 管错误转译”。
有时候还要防模型自己打转，【ToolCallLimitMiddleware】 可以直接卡住调用次数。



** 四、【工具规模化】。（10 个工具靠人管，谁都能说清每个工具是干什么的。【100 个工具就得上规范】。几千个工具的时候，靠人管这件事本身就不成立了。） **
官方给了三条路：
（1）把发现这件事交给 【provider】（有一条硬约束：它【只支持 Anthropic 与 OpenAI】，【国产模型或本地模型，这条路走不通】）。
【ProviderToolSearchMiddleware】 会把指定的工具标记成延迟加载，由 provider 那边按需把 schema 取回来：
【
    from langchain.agents.middleware import ProviderToolSearchMiddleware
    ProviderToolSearchMiddleware(searchable_tools=["query_order", "calc_refund"])
】

**（2）【用一个便宜模型先挑工具】。**
LLMToolSelectorMiddleware 的逻辑是：每次调用之前，先把用户的问题和工具清单交给一个便宜模型，让它挑出相关的那几个，再把挑好的清单交给主模型。
【
    from langchain.agents.middleware import LLMToolSelectorMiddleware
    LLMToolSelectorMiddleware(model="gpt-4o-mini", max_tools=8, always_include=["read_skill"])
】
要留意它的解析失败策略。【默认是 'error'】，【挑工具的模型如果吐不出合法结构，整条请求就失败了。可以改成 'all' 兜底成「全给」，宁可多花点 token 也别把请求打断】。

**（3）【自己搭一个工具网关】。**
思路一句话：【货架全量注册，模型只看清单】。 【工具注册进一张表，每轮按当前的检索意图捞出 top-N】，用 request.override(tools=...) 注入。
【

    class ToolGatewayMiddleware(AgentMiddleware):
          def wrap_model_call(self, request, handler):
             query = last_human_text(request.messages)
             on_shelf = self.shelf.names()
             # 只接管货架上的工具，别的中间件注入的工具原样保留
             keep = [t for t in (request.tools or []) if t.name not in on_shelf]
             visible = keep + self.shelf.search(query, top_k=self.top_k)
             return handler(request.override(tools=visible))
】

这段代码里有一行特别容易踩空，我单独拎出来说。
request.override(tools=...) 是整份替换，不是增量合并。你只挑了 8 个工具注入，另外那些中间件自己加的工具也会被一起抹掉。
我自己写 Skills 中间件时撞上过这个。技能清单进上下文了，模型却调不到读技能正文的工具，报 Error invoking tool，查了半天才发现是网关把工具吃掉了。

【正确做法就是上面那样，先把不在货架上的工具捞出来，原样带着走】。

网关真正难的地方不在代码，在三个工程约定。
（1）【命名规范】。 工具名按【 {域}_{对象}_{动作} 】组织，例如 order_refund_submit。前缀天然就是分组，检索和权限都能直接按前缀切。
（2）【危险分级】。 【只读、写、危险】三档分开。危险操作不进自动检索结果，就算关键词命中也得显式放行。删库这个动作，不该因为用户说了句「清理一下」就出现在模型面前。
（3）【货架与清单分离】。 注册是全量注册，可见是【按需可见】。这两件事分开之后，你能同时得到完整的能力覆盖和可控的上下文成本。

整条链路如下：
开始
⬇️
第一步：货架（全量注册）。几千个工具都在，但只在库里。
⬇️
第二步：检索（按当前意图打分）。先滤掉危险档，再取 top-N。
⬇️
第三步：清单（注入给模型）。只有命中的几个 + 中间件自带的工具。
⬇️
第四步：模型决定调用哪一个
⬇️
第五步：ToolNode 执行。货架上的工具始终可执行。
⬇️
结束


跑一遍这套网关，账是这样的：
货架共 63 个工具｜分组：dom00 3，dom01 3，dom02 3｜分级：read 33，write 22，danger 8
全量 63 个工具：13,799 token ＝ 200K 窗口的 6.9%
命中 8 个（上限 8），模型侧账单从 13,799 降到 1,669 token

Agent 注册的工具总数 : 63
模型这一轮实际看到 : 9 个

账单降到原来的 1/8。第 9 个是 read_skill，来自 Skills 中间件，被网关原样保留了下来。
把货架换成 7000 个工具，模型侧依然是 9 个。这就是规模化之后还能管住的原因。



五、【Skills】（工具解决的是「能做什么」，接下来是「该怎么做」） 是什么：把工序写成一个文件夹
工具给了它能做的事，没给做事的方法。【Skills 的思路是：把方法写成一个文件】。

refund-flow/
├── SKILL.md # 主文件，写工序
├── references/policy.md # 细则，需要时再读
└── scripts/ # 脚本，需要时再跑

SKILL.md 的结构很轻。开头一段 frontmatter，必填的只有两个字段：
【
    ---
    name: refund-flow
    description: 处理客户退款申请的标准工序。当用户提出退款、退货、退钱、订单取消、售后补偿等请求时使用，覆盖查单、试算、审批判断、提交与回执全流程。
    ---
】

关键在于它怎么进上下文，这一层叫做【渐进披露】：
开始
⬇️
第一层：元数据常驻。name + description，约 100 token
⬇️
第二层：任务命中时才读。SKILL.md 正文
⬇️
第三层：正文里引用的资源。references / scripts，按需再读
⬇️
结束

启动的时候，模型只看到 skill 的名字和那句 description。任务命中哪条，它自己去读那条的正文。正文里提到的细则文件，要用了再读。
（1）有个观念得掰一下：【Skills 不是「更弱的 MCP」】。
流程、判据、输出格式这几类东西，本来就没法用函数签名表达。你没法定义一个函数叫「按公司规定判断这笔退款该不该批」，因为它的判断依据是一段话。

（2）还有一条实操提醒，我认为是 Skills 最容易翻车的地方。【description 是唯一的触发入口。 模型只凭这一句话决定要不要用你这条技能】。
写得含糊，例如「帮助处理售后相关事项」，条件相近的场景全都命中不了，这条技能等于白写。写得具体，把触发场景一个个列出来，命中率立刻不一样。


** 六、【MCP 与 Skills，到底什么关系】（它们确实容易混，因为都在解决「模型能力不够」这件事）**

（1）先把分层讲清楚：
维度	                MCP（能力层）	                    Skills（过程层）
给什么	            能调用的动作	                    事情该怎么做
单元形态	            函数签名加描述	                    文件夹加段落文字
谁定义	            server 作者，跨团队跨语言	        业务方，跟着流程变
怎么用上	            模型直接调用	                    模型先读正文，再照正文办事
触发方式	            工具名与描述匹配意图	            description 匹配意图，再读正文
上下文成本	        全量常驻，单工具约 220 token	    清单常驻约 100 token，正文按需
失败的样子	        调错工具、参数填错	                压根不触发，或触发了不照做
典型场景	            查订单、发通知、提工单	            退款流程、周报格式、评审清单

右边这一列有个共同点：它们的答案都是一段话。左边这一列也有个共同点：它们的答案都能写成一行签名。
于是判断口径就出来了：【能用函数签名说清的事交给 MCP，必须用一段话才能说清的事交给 Skills】。


（2）具体需求时，按这张表归位：
需求	                        落在哪一层	                理由
让 Agent 能查订单             MCP	                    输入输出明确，两个参数
让 Agent 按退款流程办事	    Skills	                步骤顺序与审批判据要说清
让 Agent 出周报	            Skills	                四段结构、统计口径、字数限制
让 Agent 调内部 API	        MCP	                    接口定义现成
让 Agent 处理一笔退款	        两层都要	                工序来自 Skills，动作来自 MCP

【最后一行是常态。真实任务几乎都要两层叠起来】。


七、框架自带的 Skills，与它的一条边界
（1）先看现成的怎么用。deepagents 里一行接入：
【
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend
    agent = create_deep_agent(
            model=model,
            skills=["./skills"],
            backend=FilesystemBackend(),
    )

】

我把它的 SkillsMiddleware 拆开看过，实现很干净，值得照着写。
<1> before_agent 阶段扫各来源目录，解析 frontmatter，把元数据写进 state["skills_metadata"]。
<2> state 里已经有了就直接返回 None，所以一次会话只扫一遍。
<3> wrap_model_call 阶段把技能清单追加进 system message，走 request.override 写回。
<4> 多来源按顺序加载，同名后者覆盖前者，提示词里会标出哪条优先级更高。base → user → project 这种分层就是这么实现的。
<5> 加载失败的情况处理得也讲究。它会以 <skill_load_warnings> 的形式注入，并明确标注这是诊断信息、不得当作指令执行。这条写法的价值在防提示注入，值得抄。

但这里有一条边界:
<1> SkillsMiddleware 自己不注册任何工具。它的 tools 是空的。技能正文靠谁读？靠 read_file。而 read_file 这个工具来自 deepagents 的另一个中间件，文件系统那一个。
<2> 把 SkillsMiddleware 单独拿到纯 create_agent 里用，会发生什么？模型看得到技能清单，知道有这么两条技能，却没有工具去读它们的正文。

清单上写着路径，模型照着路径伸手，抓了个空。这不是抱怨官方实现。它在 deepagents 那套组合里工作得很好。
我想说的是：「读正文」这件事得有工具来承担，而这件事没人替你兜底。

（2）【顺手把几个校验规则列一下，都是容易踩的】：

规则	                                    触发时的行为
name 必须与目录名一致	                    只警告，照样加载
name 只允许小写字母、数字、连字符	        不规范会警告
name 不超过 64 字符	                    超了会警告
description 不超过 1024 字符	            【静默截断，只保留前 1024】
SKILL.md 不超过 10MB	                    超了跳过，防的是 DoS
allowed_tools 里列的工具	                只渲染进提示词，不做任何强制检查

最后一条要特别说。allowed_tools 写的是「这条技能允许用哪些工具」，但它在实现里只是被拼进提示词里给模型看，没有任何运行时检查。



** 八、【自己写一个 Skills 中间件】**
知道边界之后，自己写一个就不难了。核心逻辑 4 步，代码 100 行上下：
【
    class SkillLibraryMiddleware(AgentMiddleware):
        state_schema = SkillsState
        def __init__(self, skill_dirs, tool_name="read_skill"):
            super().__init__()
            self.library = SkillLibrary(skill_dirs)
            self.tools = [self._build_read_tool()]     # 关键：自己提供读正文的工具

        def before_agent(self, state, runtime):        # 扫目录、解析元数据
            if state.get("skills_metadata"):
                return None
            metas, warnings = self.library.scan()
            return {"skills_metadata": [m.to_state() for m in metas],
                    "skills_warnings": warnings}

        def wrap_model_call(self, request, handler):   # 清单进 system message
            return handler(self._inject(request))
】

（1）四个设计要点，前三个是常识，第四个是实测踩出来的。
    <1>【路径白名单】。
    【技能正文是磁盘上的文件，路径是模型给的】。【模型的路径来自它读到的清单，但你不能假设它一定守规矩】。
    ../ 一个目录穿越，就能把服务器上任意一个文件读进上下文。这一条是安全底线，不是可选项。
    【
        root = Path(meta.root).resolve()
        target = (root / file).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            return f"[read_skill] 路径越界，已拒绝：{file}"
    】
    【先 resolve 再比对，别用字符串前缀判断。  .. 和各种软链接的变体能绕过简单的字符串检查】。

    <2>【清单进 system message，别塞成一条消息】。
    【技能清单是每轮都要用的内容，放进 system message 才能吃到 prompt 缓存】。塞成一条普通消息，每轮都在变，缓存直接失效。

    <3>【正文绝不预加载】。
    【wrap_model_call 里只注入 name 和 description】。【正文等模型自己调 read_skill 去读】。这一条守住了，Skills 的成本优势才成立。

    <4>【同步与异步钩子都要实现】。
    自己写和用官方（deepagents）的差异，一张表说清：

    对比项	                    官方 SkillsMiddleware	                自己实现
    读正文的工具谁提供	            依赖文件系统中间件	                        自己注册 read_skill
    能否脱离 deepagents	        不能，缺了文件系统就没法用	                能，核心逻辑自包含
    allowed_tools 是否强制	    只进提示词	                            可按需做成运行时校验
    多源优先级	                支持，后者覆盖前者	                        需要自己加
    路径白名单	                由文件系统中间件负责	                    自己负责，必须做

    要接进 deepagents 那套现成体系，用它自带的。要嵌进自己的平台、要控制读文件这条路径、要做工具级强制，自己写。



** 九、【合体：一条完整工序串起两层】 **
两层都齐了，走一遍真实场景。
用户说：客户说键盘有质量问题，要退款，订单号 SO20260912002，已经开票了。
这个任务里，工序来自 Skills，动作来自 MCP。两个 server 各走一种传输，正好一起验。
【
    connections = {
        "order": stdio_conn("order_server.py"),    # 本地进程，stdio
        "kb": http_conn(port),                     # 常驻服务，streamable-http
    }
    tools = await pose_get_tools(connections)
    built = build_agent(model, tools=tools)        # 注册 2 个中间件：技能库 + 工具
    result = await built.agent.ainvoke({"messages": [{"role": "user", "content": QUESTION}]})
】
跑起来是这样：

开始
⬇️
用户提问：处理一笔退款
⬇️
Agent 启动
⬇️
技能清单进 system message。只有 name + description
⬇️
模型读清单，判断命中。refund-flow
⬇️
调 read_skill 读正文。拿到 5 步工序
⬇️
按工序调 MCP 工具。查政策 -> 查订单 -> 试算 -> 提交
⬇️
出回执：工单号 / 金额 / 到账时间 / 依据条款

实际输出：
【
stdio : order_server -> ['query_order', 'calc_refund', 'submit_refund']
http : kb_server -> ['search_policy']

system message 里出现技能清单 : True
system message 里出现技能正文 : False
system message 长度 : 600 字符

第 1 轮｜模型看到 5 个工具｜动作：read_skill
第 2 轮｜模型看到 5 个工具｜动作：search_policy
第 3 轮｜模型看到 5 个工具｜动作：query_order
第 4 轮｜模型看到 5 个工具｜动作：calc_refund
第 5 轮｜模型看到 5 个工具｜动作：submit_refund
第 6 轮｜模型看到 5 个工具｜动作：最终回答
】
第 1 轮先读工序，第 2 到第 5 轮照着工序办事，第 6 轮出结果。


看看第 1 轮读到的正文，这是我那份 skill 的开头：
【
# 退款处理工序
按下面 5 步走，不要跳步。每一步都要拿到上一步的返回值再继续。

## 第 1 步：查订单
调用 query_order(order_no, tenant_id)。
拿不到订单时直接回复客户「未查到该订单」，不要继续往下走。
】
正文 674 个字符，只在命中时才进上下文。system message 里的清单是 600 个字符，常驻。
两件事同时发生了。技能清单不预加载正文，工具定义也不全量上桌。



最后出结果，跑通的输出是这样：
【
已受理。工单号 RF912002，退款金额 458.00 元，走质量问题通道，运费与税点全免。
到账时间 1 到 3 个工作日。您需要把发票原件寄回，地址我发到您手机上。
依据：refund.window 质量问题 30 天内可退；refund.invoice 已开票需财务先冲红。
】
回执里四个要素都齐了。金额来自试算工具的返回值，两条依据来自政策检索工具，我那份 skill 里明确写了「金额、时间、政策条款三项全部来自工具返回值，不要自己编」。



这就是工序的价值。 它把「该拿哪些数据」「该按什么顺序」「哪几个字段不能自己编」这三件事，从模型的自由发挥变成了明确要求。
顺手把货架模式叠上去，同一个 Agent 多挂一个中间件：
【
货架 404 个工具，模型看到 9 个
['read_skill', 'calc_refund', 'query_order', 'search_policy',
'dom00_order_query_0000', 'dom00_order_query_0080', ...]
】
工序、动作、成本控制，三样都在位了。




十、【把这两层合起来看】
（1）MCP 让 Agent 有能力，Skills 让 Agent 有章法。
    <1>只给能力，它会乱试。手里攥着退款工具，却不问原因直接提交，把该走的审批跳过去。
    <2>只给章法，它无从下手。工序写得再清楚，没有工具去查订单，它只能干看着那 5 个步骤。

(2)MCP 接入五步：
    <1>【先探协议】，确认 server 支持哪几种传输，【本地还是远程】。
    <2>【再拿工具】，get_tools 起手，有状态的场景换成会话复用。
    <3>【然后处理鉴权、重名、错误、重试这四件事】。
    <4>接着算一遍工具定义的账，看占到窗口的百分之几。
    <5>最后决定要不要上货架。

(3)Skills 接入四步：
    <1>【先把 description 写具体】，把触发场景一条条列出来。
    <2>【再控制正文长度】，细则推到 references 里去。
    <3>然后【决定读正文的工具由谁提供】，是借现成的还是自己注册一个。
    <4>最后给【路径白名单】兜底。

回到这篇开头那笔账。
工具定义那 6 万 token，MCP 自己解决不了，它只负责把工具送进来。真正把它按住的，是「别一次全给」这个思路。货架解决工具那一半，任务命中才加载解决章法那一半。
两半加起来，一个 Agent 才可能在几百上千个工具面前保持清醒。


工序和工具都齐了，下一个问题自然会冒出来：这些能力该不该塞进同一个 Agent。
查订单的、写文案的、审合同的，全堆在一个 system prompt 里，上下文又开始膨胀，权责也开始模糊。
【下一步该聊的，是把一个 Agent 拆成几个】

"""

# 输出侧：让 AI 稳定吐 JSON
def print_hi():

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()