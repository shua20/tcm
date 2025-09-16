import gradio as gr
from transformers import pipeline

# 1. 加载我们的AI模型
model_repo = "hwazi/tcmauthor"
pipe = pipeline("text-classification", model=model_repo)

# 2. 定义我们最终的、带有“置信度”判断的分析函数
def analyze_text(text):
    if not text or not text.strip():
        return {"结果": "请输入有效文本进行分析。"}
    try:
        # 使用 top_k=None 获取所有分类的概率
        predictions = pipe(text, top_k=None)
        
        # Gradio 可能会把结果包在另一个列表里，我们做个兼容
        if isinstance(predictions, list) and len(predictions) > 0 and isinstance(predictions[0], list):
            predictions = predictions[0]

        # 找到置信度最高的那个预测结果
        highest_confidence_prediction = predictions[0]
        
        # 我们设定一个50%的置信度门槛
        CONFIDENCE_THRESHOLD = 0.5

        # 如果模型最自信的判断不是“合规”，并且它的把握超过了50%
        if highest_confidence_prediction['label'] != '合规' and highest_confidence_prediction['score'] > CONFIDENCE_THRESHOLD:
            # 我们才把它当作一个真正的违规项报告出来
            return {
                highest_confidence_prediction['label']: f"{highest_confidence_prediction['score']:.2%}"
            }
        else:
            # 否则，一律视为合规
            return {"结果": "恭喜！未检测到明显违规风险。"}

    except Exception as e:
        return {"错误": str(e)}

# 3. 创建并命名Gradio界面为 demo
demo = gr.Interface(
    fn=analyze_text,
    inputs=gr.Textbox(lines=10, placeholder="输入要分析的文本..."),
    outputs="json",
    title="本草和鸣内容助手 AI 引擎"
)

# 4. 启动服务
demo.launch()