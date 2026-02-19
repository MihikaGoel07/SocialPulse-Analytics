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

    # 📊 Premium Donut Chart
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#ffffff') 
    colors = ['#003366', '#d32f2f', '#cfd8dc'] 
    wedges, texts, autotexts = ax.pie([p, n, neu], labels=["Pos", "Neg", "Neu"], autopct='%1.1f%%', 
                                      startangle=140, colors=colors, pctdistance=0.75, 
                                      textprops={'color':"#455a64", 'weight':'bold'})
    plt.setp(autotexts, size=10, weight="bold", color="white")
    ax.add_artist(plt.Circle((0,0), 0.70, fc='white'))
    ax.axis("equal")

    # 📈 Dashboard Metric Cards (HTML)
    metrics_html = f"""
    <div style='display: flex; gap: 15px; justify-content: space-between; margin-bottom: 20px;'>
        <div style='background: white; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; flex: 1; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.02);'>
            <p style='margin: 0; font-size: 13px; color: #64748b; font-weight: 600;'>TOTAL VOLUME</p>
            <h2 style='margin: 5px 0; color: #1e293b; font-size: 28px;'>{total}</h2>
        </div>
        <div style='background: white; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; border-top: 4px solid #003366; flex: 1; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.02);'>
            <p style='margin: 0; font-size: 13px; color: #003366; font-weight: 600;'>POSITIVE REACH</p>
            <h2 style='margin: 5px 0; color: #1e293b; font-size: 28px;'>{p}</h2>
        </div>
        <div style='background: white; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; border-top: 4px solid #d32f2f; flex: 1; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.02);'>
            <p style='margin: 0; font-size: 13px; color: #d32f2f; font-weight: 600;'>CRITICAL FEEDBACK</p>
            <h2 style='margin: 5px 0; color: #1e293b; font-size: 28px;'>{n}</h2>
        </div>
    </div>
    """

    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(tmp.name, index=False)

    return metrics_html, fig, df, tmp.name

# 🎨 ENTERPRISE CSS
custom_css = """
.gradio-container { background-color: #f8fafc !important; font-family: 'Inter', sans-serif !important; }
.header-box { background: #003366; padding: 40px; border-radius: 0 0 24px 24px; margin: -20px -20px 40px -20px; text-align: center; color: white; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1); }
.main-card { background: white; border-radius: 16px; border: 1px solid #e2e8f0; padding: 20px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); }
.primary-btn { background: #003366 !important; border: none !important; border-radius: 8px !important; padding: 10px 24px !important; font-weight: 600 !important; }
.secondary-card { background: white; border-radius: 12px; border: 1px solid #e2e8f0; }
"""

with gr.Blocks(css=custom_css) as demo:
    # 1. Top Navigation/Header
    gr.HTML("""
    <div class="header-box">
        <h1 style="font-size: 32px; font-weight: 800; margin: 0; letter-spacing: -0.5px;">SocialPulse <span style="color: #60a5fa;">AI</span></h1>
        <p style="opacity: 0.8; font-size: 16px; margin-top: 8px;">Institutional Grade Sentiment Analysis & Audience Intelligence</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=3):
            url_input = gr.Textbox(label="Video Source Intelligence", placeholder="Enter YouTube URL for deep analysis...", container=True)
        with gr.Column(scale=1):
            analyze_btn = gr.Button("Execute Analysis", variant="primary", elem_classes="primary-btn")

    # 2. Main Dashboard Metrics
    summary_html = gr.HTML("<div style='height: 100px; border: 2px dashed #e2e8f0; border-radius: 12px; display: flex; align-items: center; justify-content: center; color: #94a3b8;'>Awaiting data stream...</div>")
    
    # 3. Data Visualization Row
    with gr.Row():
        with gr.Column(scale=1, elem_classes="main-card"):
            gr.Markdown("### 📊 Audience Distribution")
            chart_output = gr.Plot(show_label=False)
            download_btn = gr.File(label="Export Audit Report (CSV)")
        
        with gr.Column(scale=2, elem_classes="main-card"):
            gr.Markdown("### 🔍 Granular Comment Analysis")
            table_output = gr.Dataframe(headers=["Comment", "Sentiment", "Confidence"], wrap=True, max_height=420)

    analyze_btn.click(analyze, inputs=url_input, outputs=[summary_html, chart_output, table_output, download_btn])

if __name__ == "__main__":
    demo.launch()