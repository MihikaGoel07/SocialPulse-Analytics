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
        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=-1
        )
    return sentiment_pipeline

# ... [Keep your existing extract_video_id and get_comments functions here] ...

def analyze(video_url):
    comments = get_comments(video_url)
    if not comments:
        return "⚠️ Error: Unable to fetch comments. Check URL or API Key.", None, None, None

    model = get_model()
    sentiments, detailed_results = [], []

    for comment in comments:
        result = model(comment[:512])[0]
        label, score = result["label"], result["score"]

        if score < 0.65:
            final_sentiment = "Neutral"
        elif label == "POSITIVE":
            final_sentiment = "Positive"
        else:
            final_sentiment = "Negative"

        sentiments.append(final_sentiment)
        detailed_results.append([comment, final_sentiment, f"{score:.2%}"])

    counts = Counter(sentiments)
    pos, neg, neu = counts.get("Positive", 0), counts.get("Negative", 0), counts.get("Neutral", 0)

    # 📊 Professional Chart Styling
    plt.rcParams['font.family'] = 'sans-serif'
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor('#ffffff') 
    colors = ['#2b6cb0', '#e53e3e', '#718096'] # Navy, Soft Red, Slate Gray
    ax.pie([pos, neg, neu], labels=["Positive", "Negative", "Neutral"], 
           autopct="%1.1f%%", startangle=140, colors=colors, pctdistance=0.85)
    
    # Draw a white circle in the center for a "Donut" look (more modern)
    centre_circle = plt.Circle((0,0), 0.70, fc='white')
    fig.gca().add_artist(centre_circle)
    ax.axis("equal")

    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(temp_file.name, index=False)

    summary_html = f"""
    <div style='display: flex; justify-content: space-around; text-align: center; color: #1a202c;'>
        <div><p style='font-size: 12px; color: #718096;'>TOTAL</p><b style='font-size: 20px;'>{len(sentiments)}</b></div>
        <div><p style='font-size: 12px; color: #2b6cb0;'>POSITIVE</p><b style='font-size: 20px;'>{pos}</b></div>
        <div><p style='font-size: 12px; color: #e53e3e;'>NEGATIVE</p><b style='font-size: 20px;'>{neg}</b></div>
        <div><p style='font-size: 12px; color: #718096;'>NEUTRAL</p><b style='font-size: 20px;'>{neu}</b></div>
    </div>
    """
    
    return summary_html, fig, df, temp_file.name

# 🎨 PROFESSIONAL CSS OVERHAUL
custom_css = """
body { background-color: #f7fafc; }
.gradio-container { max-width: 1100px !important; margin: auto; }
.header-container { text-align: center; padding: 30px 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 30px; }
.analyze-btn { background: #2b6cb0 !important; color: white !important; font-weight: 600 !important; border-radius: 8px !important; }
.download-btn { border: 1px solid #e2e8f0 !important; background: white !important; }
/* Clean up borders and shadows */
.gr-box { border-radius: 12px !important; border: 1px solid #e2e8f0 !important; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important; }
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="blue")) as demo:
    
    # Clean Header
    gr.HTML("""
    <div class="header-container">
        <h1 style="color:#2d3748; font-size: 2.2em; font-weight: 800; letter-spacing: -1px;">SocialPulse <span style="color:#2b6cb0;">AI</span></h1>
        <p style="color:#718096; font-size: 1.1em; margin-top: 5px;">Enterprise YouTube Sentiment Intelligence Dashboard</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=4):
            url_input = gr.Textbox(
                label="Video Intelligence Source", 
                placeholder="https://www.youtube.com/watch?v=...",
                container=True
            )
        with gr.Column(scale=1):
            analyze_btn = gr.Button("Run Analysis", variant="primary", elem_classes="analyze-btn")

    with gr.Row():
        with gr.Column(scale=1):
            summary_html = gr.HTML("<p style='text-align:center; color:#718096;'>Awaiting data...</p>")
            chart_output = gr.Plot(show_label=False)
            download_output = gr.File(label="Export Raw Data", elem_classes="download-btn")
        
        with gr.Column(scale=2):
            table_output = gr.Dataframe(
                headers=["Comment", "Sentiment", "Confidence"],
                datatype=["str", "str", "str"],
                wrap=True,
                max_height=500
            )

    analyze_btn.click(
        analyze,
        inputs=url_input,
        outputs=[summary_html, chart_output, table_output, download_output]
    )

if __name__ == "__main__":
    demo.launch()