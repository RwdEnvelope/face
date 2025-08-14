import dashscope
from typing import Dict, Any
from pathlib import Path
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
import os

# 加载 API Key
load_dotenv()
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

class VideoAnalysisAgent:
    def __init__(self, model: str = "qwen-vl-plus-2025-05-07"):
        self.model = model

    def __call__(self, state: Dict[str, Any]) -> Dict[str, Any]:
        video_path = state["video_path"]
        prompt = (
            "请分析该视频中的人物行为、面部表情、情绪状态、动作姿态"
            "简要描述面试者的肢体语言和情绪表现，不需要逐帧分析。"
            "用连三句话描述动作表情，推测情绪即可，不用很长"
        )

        path = Path(video_path).resolve()
        print(f" 视频文件路径: {path}")
        print(f" 视频文件是否存在: {path.exists()}")
        
        if not path.exists():
            return {"error": f"找不到视频文件: {path}"}
        
        # 检查文件大小
        file_size = path.stat().st_size
        print(f" 视频文件大小: {file_size} bytes")
        
        if file_size < 1000:  # 小于1KB的文件可能损坏
            return {"error": f"视频文件太小，可能损坏: {file_size} bytes"}

        # 检查文件扩展名
        file_ext = path.suffix.lower()
        supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        if file_ext not in supported_formats:
            return {"error": f"不支持的视频格式: {file_ext}"}
        
        # DashScope 支持 video 分析的模型必须支持 video 文件
        messages = [
            {
                "role": "user",
                "content": [
                    {"video": str(path)},
                    {"text": prompt}
                ]
            }
        ]
        
        print(f" 使用视频格式: {file_ext}")
        print(f" 视频文件路径: {str(path)}")

        response = dashscope.MultiModalConversation.call(
            model=self.model,
            messages=messages,
            result_format="message"
        )

        try:
            # 检查响应状态
            if response.get("status_code") != 200:
                error_msg = response.get("message", "未知错误")
                print(f" 视频分析API返回错误: {error_msg}")
                return {"error": f"视频分析失败: {error_msg}"}
            
            content = response["output"]["choices"][0]["message"]["content"]
        except Exception as e:
            print(f" 视频分析响应解析失败: {e}")
            print(f" 原始响应: {response}")
            return {"error": f"模型响应解析失败: {e}", "raw_response": response}

        description = []
        for item in content:
            if "text" in item:
                description.append(item["text"].strip())

        video_analysis_text = "\n".join(description)
        print(f" 视频分析结果: {video_analysis_text}")
        
        return {
            **state,
            "video_analysis": video_analysis_text
        }
    
class VideoState(dict):
    video_path: str
    video_analysis: str

def build_video_graph():
    builder = StateGraph(VideoState)

    builder.add_node("VideoAnalysis", VideoAnalysisAgent())
    builder.add_edge(START, "VideoAnalysis")
    builder.add_edge("VideoAnalysis", END)

    return builder.compile()
