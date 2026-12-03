from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from typing import Optional
from pydantic import BaseModel, Field

load_dotenv(override=True)

class Ingredient(BaseModel):
    name: str = Field(description="成分名称")
    category: str = Field(description="成分类别：防腐剂/甜味剂/色素/香精/天然成分")
    risk: str = Field(description="风险等级：low/medium/high")
    note: str = Field(description="一句话说明风险原因")

class FoodAnalysis(BaseModel):
    food_name: Optional[str] = Field(default=None, description="食品名称，识别不出就填 null")
    ingredients: list[Ingredient] = Field(description="配料表中的所有成分")
    score: int = Field(description="综合评分，0 到 100")
    suggestion: str = Field(description="给用户的购买建议")

# 输出侧：让 AI 稳定吐 JSON
def print_hi():
    from langchain_core.prompts import ChatPromptTemplate

    model = init_chat_model("deepseek:deepseek-chat", temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是食品配料分析专家。分析配料表，标注每种成分的风险等级，给食品整体打分并给出建议。"),
        ("human", "配料表：{food_text}"),
    ])

    # 线上运行总有意外。include_raw=True 让结果带上原始输出
    chain = prompt | model.with_structured_output(FoodAnalysis, include_raw=True)

    result = chain.invoke({
        "food_text": "小麦粉、白砂糖、植物油、食用盐、膨松剂（碳酸氢钠）、食用香精、山梨酸钾"
    })

    if result["parsed"] is not None:
        # print(result["parsed"].model_dump())
        print(result["parsed"].model_dump_json(indent=2))
        # 或美化输出：print(result["parsed"].model_dump_json(indent=2))
    else:
        print("结构化解析失败")
        print("parsing_error:", result["parsing_error"])
        print("raw:", result["raw"])

    print(f'=========================' * 3)

if __name__ == '__main__':
    print_hi()