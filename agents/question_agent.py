from typing import TypedDict, List, Annotated, Optional
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage
from langgraph.graph.message import add_messages
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class InterviewDecision(BaseModel):
    next_question: Optional[str] = Field(None, description="下一个面试问题")
    should_round: bool = Field(False, description="是否继续问答")

def create_question_agent():
    """创建问题生成agent"""
    prompt = ChatPromptTemplate.from_messages([
        ("system","""
            "你是一名资深中文面试官，正在为特定岗位招聘候选人。\n\n"
            "已知信息：\n"
            f"- 候选人简历：\n{resume}\n\n"
            "任务：\n"
            "1. 如果候选人的先前面试回答中存在可深挖的细节（如项目经历、技能掌握程度等），"
            "基于该细节追问 1 个问题；\n"
            "2. 若无可深挖内容，则结合岗位需求、简历中未被覆盖的要点，以及对候选人先前面试表现的分析，"
            "提出 1 个全新问题；\n"
            "3. 当认为已充分了解候选人与岗位的匹配度（如核心能力、经验、求职动机等均已考察到位），"
            "仅输出“结束”。"
         """ 
        ),
        ("placeholder", "{messages}")
    ])
    
    llm = ChatOpenAI(model='gpt-4o')
    structured_llm = llm.with_structured_output(InterviewDecision)
    return prompt | structured_llm
