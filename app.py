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
    colors = ['#E91E63', '#9C27B0', '#F8BBD0'] # Chic Pink, Deep Lilac, Soft Blush
    wedges, texts, autotexts = ax.pie([p, n, neu], labels=["Love", "Critique", "Neutral"], autopct='%1.1f%%', 
                                      startangle=140, colors=colors, pctdistance=0.75)
    plt.setp(autotexts, size=9, weight="bold", color="white")
    ax.add_artist(plt.Circle((0,0), 0.70, fc='white'))
    ax.axis("equal")

    # 🎀 Elegant Metric Cards (HTML)
    metrics_html = f"""
    <div style='display: flex; gap: 20px; justify-content: space-between; margin-bottom: 25px;'>
        <div style='background: white; padding: 20px; border-radius: 20px; border: 1px solid #FCE4EC; flex: 1; text-align: center; box-shadow: 0 10px 20px rgba(233,30,99,0.05);'>
            <p style='margin: 0; font-size: 11px; color: #AD1457; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;'>Total Voice</p>
            <h2 style='margin: 5px 0; color: #4A148C; font-size: 32px; font-family: serif;'>{total}</h2>
        </div>
        <div style='background: #FCE4EC; padding: 20px; border-radius: 20px; border: 1px solid #F8BBD0; flex: 1; text-align: center;'>
            <p style='margin: 0; font-size: 11px; color: #C2185B; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;'>Positive Vibes</p>
            <h2 style='margin: 5px 0; color: #880E4F; font-size: 32px; font-family: serif;'>{p}</h2>
        </div>
        <div style='background: white; padding: 20px; border-radius: 20px; border: 1px solid #F3E5F5; flex: 1; text-align: center; border-right: 5px solid #9C27B0;'>
            <p style='margin: 0; font-size: 11px; color: #7B1FA2; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;'>Critiques</p>
            <h2 style='margin: 5px 0; color: #4A148C; font-size: 32px; font-family: serif;'>{n}</h2>
        </div>
    </div>
    """

    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(tmp.name, index=False)

    return metrics_html, fig, df, tmp.name

# 🎨 "MODERN MUSE" CSS
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;1,700&family=Inter:wght@400;600&display=swap');
.gradio-container { background-color: #FFF9FB !important; font-family: 'Inter', sans-serif !important; }
.hero-header { background: linear-gradient(135deg, #4A148C 0%, #AD1457 100%); padding: 50px; border-radius: 0 0 40px 40px; text-align: center; color: white; margin-top: -20px; box-shadow: 0 15px 30px rgba(74,20,140,0.15); }
.elegant-btn { background: #AD1457 !important; border: none !important; border-radius: 50px !important; color: white !important; font-weight: 600 !important; transition: all 0.3s ease !important; }
.elegant-btn:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(173,20,87,0.3) !important; }
.data-card { background: white; border-radius: 24px; border: 1px solid #FCE4EC; padding: 25px; box-shadow: 0 10px 25px rgba(0,0,0,0.02); }
"""

with gr.Blocks(css=custom_css) as demo:
    # 1. Hero Navigation
    gr.HTML("""
    <div class="hero-header">
        <h1 style="font-family: 'Playfair Display', serif; font-size: 42px; font-style: italic; margin: 0;">SocialPulse <span style="font-weight: 400; opacity: 0.9;">Analytics</span></h1>
        <p style="opacity: 0.8; font-size: 16px; margin-top: 10px; font-weight: 300; letter-spacing: 1px;">Where Audience Insight Meets Elegant Intelligence</p>
    </div>
    """)

    with gr.Row(variant="panel"):
        with gr.Column(scale=3):
            url_input = gr.Textbox(label="Video Insight URL", placeholder="Discover the conversation behind the link...", container=True)
        with gr.Column(scale=1):
            analyze_btn = gr.Button("Analyze Insights", variant="primary", elem_classes="elegant-btn")

    # 2. Key Metrics
    summary_html = gr.HTML("<div style='height: 100px; display: flex; align-items: center; justify-content: center; color: #AD1457; font-style: italic;'>Ready to unveil the data...</div>")
    
    # 3. Insights Display
    with gr.Row():
        with gr.Column(scale=1, elem_classes="data-card"):
            gr.Markdown("### 🌸 Audience Sentiment")
            chart_output = gr.Plot(show_label=False)
            download_btn = gr.File(label="Download Executive Report")
        
        with gr.Column(scale=2, elem_classes="data-card"):
            gr.Markdown("### ✨ Detailed Commentary")
            table_output = gr.Dataframe(headers=["Comment", "Sentiment", "Confidence"], wrap=True, max_height=450)

    analyze_btn.click(analyze, inputs=url_input, outputs=[summary_html, chart_output, table_output, download_btn])

if __name__ == "__main__":
    demo.launch()
    