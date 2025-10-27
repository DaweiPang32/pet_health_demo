import gradio as gr
from infer_pet import predict

def classify_image(image):
    res = predict(image, k=3)
    return "\n".join([f"{i+1}. {c}: {p:.2%}" for i,(c,p) in enumerate(res)])

demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="filepath", label="上传宠物图片"),
    outputs="text",
    title="🐾 Pet Image Classifier",
    description="基于 ResNet50 的猫狗品种识别 Demo（Oxford-IIIT Pet Dataset）"
)

if __name__ == "__main__":
    demo.launch()
