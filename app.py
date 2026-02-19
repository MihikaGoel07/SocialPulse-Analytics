import gradio as gr
from transformers import pipeline
from googleapiclient.discovery import build
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import re
import os
import tempfile

# 🔐 API & Model Setup
API_KEY = os.getenv("YOUTUBE_API_KEY")
sentiment_pipeline = None

def get_model():
    global sentiment_pipeline
    if sentiment_pipeline is None:
        sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=-1)
    return sentiment_pipeline

def extract_video_id(url):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(regex, url)
    return match.group(1) if match else None

def get_comments(video_url):
    video_id = extract_video_id(video_url)
    if not video_id or not API_KEY: return []
    youtube = build("youtube", "v3", developerKey=API_KEY)
    try:
        request = youtube.commentThreads().list(part="snippet", videoId=video_id, maxResults=50, textFormat="plainText")
        response = request.execute()
        return [item["snippet"]["topLevelComment"]["snippet"]["textDisplay"] for item in response.get("items", [])]
    except: return []

def analyze(video_url):
    comments = get_comments(video_url)
    if not comments: return "Error", None, None, None

    model = get_model()
    sentiments, detailed_results = [], []

    for comment in comments:
        result = model(comment[:512])[0]
        label, score = result["label"], result["score"]
        if score < 0.65: final = "Neutral"
        elif label == "POSITIVE": final = "Positive"
        else: final = "Negative"
        sentiments.append(final)
        detailed_results.append([comment, final, f"{score:.1%}"])

    counts = Counter(sentiments)
    total = len(sentiments)
    p, n, neu = counts.get("Positive", 0), counts.get("Negative", 0), counts.get("Neutral", 0)

    # 🌸 Girly Professional Donut Chart
    plt.rcParams['font.family'] = 'sans-serif'
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#ffffff') 
    colors = ['#E91E63', '#9C27B0', '#F8BBD0'] 
    ax.pie([p, n, neu], labels=["Love", "Critique", "Neutral"], autopct='%1.1f%%', 
           startangle=140, colors=colors, pctdistance=0.75)
    ax.add_artist(plt.Circle((0,0), 0.70, fc='white'))
    ax.axis("equal")

    # 🎀 Metric Cards
    metrics_html = f"""
    <div style='display: flex; gap: 15px; justify-content: space-between; margin-bottom: 20px;'>
        <div style='background: white; padding: 20px; border-radius: 20px; flex: 1; text-align: center; border: 1px solid #FCE4EC;'>
            <p style='margin: 0; color: #AD1457; font-weight: 700; font-size: 10px; text-transform: uppercase;'>Total Voice</p>
            <h2 style='margin: 5px 0; color: #4A148C; font-family: serif;'>{total}</h2>
        </div>
        <div style='background: #FCE4EC; padding: 20px; border-radius: 20px; flex: 1; text-align: center;'>
            <p style='margin: 0; color: #C2185B; font-weight: 700; font-size: 10px; text-transform: uppercase;'>Positive Vibes</p>
            <h2 style='margin: 5px 0; color: #880E4F; font-family: serif;'>{p}</h2>
        </div>
        <div style='background: white; padding: 20px; border-radius: 20px; flex: 1; text-align: center; border-right: 5px solid #9C27B0;'>
            <p style='margin: 0; color: #7B1FA2; font-weight: 700; font-size: 10px; text-transform: uppercase;'>Critiques</p>
            <h2 style='margin: 5px 0; color: #4A148C; font-family: serif;'>{n}</h2>
        </div>
    </div>
    """

    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(tmp.name, index=False)

    return metrics_html, fig, df, tmp.name

# 🎨 THE CSS (Moved to launch below)
muse_css = """
.gradio-container { background-color: #FFF9FB !important; }
.hero-header { background: linear-gradient(135deg, #4A148C 0%, #AD1457 100%); padding: 40px; border-radius: 0 0 30px 30px; text-align: center; color: white; margin-bottom: 30px; }
.elegant-btn { background: #AD1457 !important; border-radius: 50px !important; color: white !important; }
.data-card { background: white; border-radius: 20px; border: 1px solid #FCE4EC; padding: 20px; }
"""

with gr.Blocks() as demo:
    gr.HTML("""
    <div class="hero-header">
        <h1 style="font-size: 36px; italic; margin: 0;">SocialPulse <span style="font-weight: 300;">Analytics</span></h1>
        <p style="opacity: 0.8; font-size: 14px;">Where Audience Insight Meets Elegant Intelligence</p>
    </div>
    """)

    with gr.Row():
        url_input = gr.Textbox(label="Video Insight URL", placeholder="Discover the conversation...", scale=3)
        analyze_btn = gr.Button("Analyze Insights", elem_classes="elegant-btn", scale=1)

    summary_area = gr.HTML("<div style='text-align:center; color:#AD1457;'>Awaiting the data...</div>")
    
    with gr.Row():
        with gr.Column(elem_classes="data-card"):
            gr.Markdown("### 🌸 Distribution")
            chart_output = gr.Plot()
            download_btn = gr.File(label="Executive Report")
        with gr.Column(elem_classes="data-card"):
            gr.Markdown("### ✨ Commentary")
            # --- REPLACE THE LINE BELOW ---
            table_output = gr.Dataframe(
                headers=["Comment", "Sentiment", "Confidence"], 
                wrap=True, 
                max_height=450,
                column_widths=["60%", "20%", "20%"]
            )

    analyze_btn.click(analyze, inputs=url_input, outputs=[summary_area, chart_output, table_output, download_btn])

# 🚀 CRITICAL: Styling parameters must be here for Gradio 6.0
if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="pink", secondary_hue="purple"),
        css=muse_css
    )