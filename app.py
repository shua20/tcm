import gradio as gr
from transformers import pipeline
import os # 引入os模块来读取环境变量

# 1. 加载我们的AI模型
model_repo = "hwazi/tcmauthor"
# 注意：第一次部署时，Render需要从Hugging Face下载模型，可能会比较慢
pipe = pipeline("text-classification", model=model_repo)

# 2. 定义分析函数 (和之前一样)
def analyze_text(text):
    if not text or not text.strip():
        return {"结果": "请输入有效文本进行分析。"}
    try:
        predictions = pipe(text, top_k=None)
        
        if isinstance(predictions, list) and len(predictions) > 0 and isinstance(predictions[0], list):
            predictions = predictions[0]

        highest_confidence_prediction = predictions[0]
        CONFIDENCE_THRESHOLD = 0.5

        if highest_confidence_prediction['label'] != '合规' and highest_confidence_prediction['score'] > CONFIDENCE_THRESHOLD:
            return {
                highest_confidence_prediction['label']: f"{highest_confidence_prediction['score']:.2%}"
            }
        else:
            return {"结果": "恭喜！未检测到明显违规风险。"}

    except Exception as e:
        return {"错误": str(e)}

# 3. 创建Gradio界面
demo = gr.Interface(
    fn=analyze_text,
    inputs=gr.Textbox(lines=10, placeholder="输入要分析的文本..."),
    outputs="json",
    title="本草和鸣内容助手 AI 引擎"
)

# 4. 【核心修正】启动服务，并监听Render指定的端口
# Render会通过一个叫'PORT'的环境变量告诉我们应该用哪个端口
port = int(os.environ.get('PORT', 7860))
demo.launch(server_name="0.0.0.0", server_port=port)
