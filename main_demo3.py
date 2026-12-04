"""LangChain系列之RAG 实战：检索质量才是分水岭"""

"""
断点 1：chunk 切分破坏了语义
答案本来在一个完整句子里，切分器把句子从中间腰斩。主语留在上一个 chunk，谓语留在下一个，检索时哪个 chunk 都和问题对不上。
另一种错配更隐蔽。库里有大量讲"怎么做"的段落，问题问的是"是什么"，粒度不匹配，召回的片段自然文不对题。

断点 2：单向量召回的精度上限
向量相似度衡量的是"长得像"，语义正确是另一回事。top-k 里经常混进形状相似但内容无关的片段，这是向量召回的固有噪声。
【【召回只负责回答"有没有可能相关"，精度要靠下一级环节保证。】】 这个道理在搜索系统里是常识，到了 RAG 教程里却没人讲。

断点 3：没有评测闭环
改了 chunk 大小，换了 embedding 模型，效果好坏全凭感觉。没有一组固定问题做回归，你永远不知道改动是变好还是变坏，上线翻车只是时间问题。
市面上的 RAG 教程普遍停在这个水平：跑通 demo 就收工，【检索质量三件事（切分策略、精排、评测）一字不提】。

数据形态            常见坑                 典型表现
长文档（几万字）    chunk 切太小            一个主题被切散，回答缺上下文
FAQ / 一问一答   一条 chunk 跨多条问答      chunk 里混进无关问题
代码 / 配置     按字符硬切                 语法被切断，语义全丢
中英混排        只用空格类分隔符            中文句子整段黏连切不动

召回只负责回答"有没有可能相关"，精度要靠下一级环节保证。
"""

"""
三步把 RAG 从能跑升到能用
1、Step 0：5 分钟跑通最小 RAG
先让链路转起来，再谈质量。环境准备两条：Docker 起 Milvus，Embedding 用 bge-m3。
【docker run -d --name milvus -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest】
Embedding 走硅基流动的免费 bge-m3 接口，模型名 Pro/BAAI/bge-m3，输出 1024 维。
2、Step 1：选对 splitter，再谈参数
递归切分（RecursiveCharacterTextSplitter）是默认选项，它沿分隔符优先级逐级下探，先段落、再句子、再标点，像顺着纹理切肉。多数文档到这一层就够，代码库换 from_language，高价值长文再考虑语义切分，后者每次切分都要调 Embedding，慢且贵，量级不同。
中文场景有一条实测结论（text2vec 社区用 1150 份真实文档验证过）：ChineseRecursiveTextSplitter 内置中文分隔符，切分质量普遍好于默认的 RecursiveCharacterTextSplitter。
CharacterTextSplitter 按字符硬切，经常把转折词腰斩成两段，遇到没有空行的中文文档甚至整篇都不切：
【
    from langchain_text_splitters import ChineseRecursiveTextSplitter
    
    splitter = ChineseRecursiveTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)
】

chunk_size 的上界也有依据。embedding 模型对输入长度有上限，bge-m3 是 8192 token，早期的 BCE、bge-large-zh 只有 512。超过上限的 chunk 会被截断，丢的是尾部信息，检索时这段内容就缺了一半。
实测数据：chunk_size 用错能掉 10% 的指标，精细调参只换来 2%。先选对量级，再谈微调。


公众号文章是 Markdown，自带标题层级，用结构切分更合适。先用 MarkdownHeaderTextSplitter 按标题分章，超长章节再递归精切，两刀组合：
【
    from langchain_text_splitters import MarkdownHeaderTextSplitter
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    # 第一刀：按标题分章，章节名自动带进每个 chunk
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")]
    )
    sections = md_splitter.split_text(md_text)   # md_text 是 Markdown 原文
    
    # 第二刀：超长章节再递归精切
    fine_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = fine_splitter.split_documents(sections)
】

3、Step 2：reranker 精排，本篇灵魂
向量召回负责广撒网，精排负责一锤定音。用交叉编码器给召回结果重新打分，10 行代码：
【
    from sentence_transformers import CrossEncoder
    
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    
    def rerank(question: str, hits, top_n: int = 5):
        pairs = [(question, h["entity"]["text"]) for h in hits]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
    return [h for h, _ in ranked[:top_n]]
】

4、Step 3：评测闭环
没有评测的优化都是玄学。我建了一组 20 条的 golden QA，覆盖公众号文章里的关键事实：

问题                                                  期望答案
作者做的第一款小程序是干什么的？                      拍配料表解读食品成分，判断值不值得买（配料说）
LangChain 1.0 的四大支柱是什么？                   LangChain、LangGraph、Deep Agent、LangSmith
作者在搜索领域做了多少年？                           11 年，五代架构
配料说用了什么 AI 模型？                           Qwen + RAG

每次改动跑一遍评测集，回答命中期望答案记 1 分，统计命中率。改动不再凭感觉：chunk 参数、embedding 模型、reranker 换不换，全部用数字说话。
我自己的结果：基线版本 20 条只对 11 条，那个翻车问题稳定答错。三步走完后 20 条对 18 条，翻车问题进了正确答案。剩下 2 条是知识库本身没覆盖的，属于边界问题，需要补文档而不是调参。
LangSmith 是这套评测的规模化版本，支持数据集、批量评测、回归对比。

"""





"""

load_dotenv(override=True)

# 建库写数据：
def print_hi():


    load_dotenv()

    COLLECTION = "jianghu_articles"
    MILVUS_URI = "http://localhost:19530"


    # 1. 加载公众号文章的 Markdown 源稿并切分
    loader = TextLoader("articles.txt", encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],  # 中文优先按句号切
    )
    chunks = splitter.split_documents(docs)

    # 2. 向量化：bge-m3 统一入口
    embed_model = init_embeddings(
        model="openai:Pro/BAAI/bge-m3",
        api_key=os.getenv("SILICONFLOW_API_KEY"),
        base_url=os.getenv("SILICONFLOW_BASE_URL"),
    )
    vectors = embed_model.embed_documents([c.page_content for c in chunks])

    # 3. 写库：主键 id，向量字段 vector，正文存 text 字段
    client = MilvusClient(MILVUS_URI)
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        dimension=1024,
        metric_type="COSINE",
    )
    data = [
        {
            "id": i,
            "vector": vectors[i],
            "text": chunks[i].page_content,
            "source": chunks[i].metadata.get("source", "articles.txt"),
        }
        for i inrange(len(chunks))
    ]
    client.upsert(collection_name=COLLECTION, data=data)
    client.flush(collection_name=COLLECTION)

    print(f'=========================' * 3)


# 检索加生成：
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="qwen3-max",
    model_provider="openai",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL"),
)
agent = create_agent(
    model=model,
    tools=[],
    system_prompt=(
"你是问答助手。只根据检索到的上下文回答，"
"上下文不足以回答时直接说不知道，"
"回答末尾标注引用来源。"
    ),
)

def rag_answer(question: str, k: int = 5):
    query_vector = embed_model.embed_query(question)
    hits = client.search(
        collection_name=COLLECTION,
        data=[query_vector],
        limit=k,
        output_fields=["text", "source"],
    )[0]
    context = "\n---\n".join(h["entity"]["text"] for h in hits)
return agent.invoke({"messages": [
        ("user", f"上下文：\n{context}\n\n问题：{question}"),
    ]})

if __name__ == '__main__':
    print_hi()
"""

def print_hi():
    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()