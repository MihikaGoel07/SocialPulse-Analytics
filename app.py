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

def extract_video_id(url):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(regex, url)
    return match.group(1) if match else None

def get_comments(video_url):
    video_id = extract_video_id(video_url)
    if not video_id or not API_KEY:
        return []

    youtube = build("youtube", "v3", developerKey=API_KEY)
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=50,
            textFormat="plainText"
        )
        response = request.execute()
        return [item["snippet"]["topLevelComment"]["snippet"]["textDisplay"] for item in response.get("items", [])]
    except Exception as e:
        print(f"API Error: {e}")
        return []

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

    # 📊 Donut Chart Styling
    plt.rcParams['font.family'] = 'sans-serif'
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor('#ffffff') 
    colors = ['#2b6cb0', '#e53e3e', '#718096']
    ax.pie([pos, neg, neu], labels=["Positive", "Negative", "Neutral"], 
           autopct="%1.1f%%", startangle=140, colors=colors, pctdistance=0.85)
    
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

# 🎨 PROFESSIONAL CSS
custom_css = """
body { background-color: #f7fafc; }
.header-container { text-align: center; padding: 20px 0; margin-bottom: 20px; }
.analyze-btn { background: #2b6cb0 !important; color: white !important; }
"""

# START BLOCKS (Note: no css or theme here for Gradio 6)
with gr.Blocks() as demo:
    gr.HTML(f"""
    <div class="header-container">
        <h1 style="color:#2d3748; font-size: 2.2em; font-weight: 800;">SocialPulse <span style="color:#2b6cb0;">AI</span></h1>
        <p style="color:#718096;">Enterprise YouTube Sentiment Intelligence Dashboard</p>
    </div>
    """)

    with gr.Row():
        url_input = gr.Textbox(label="Video URL", placeholder="Paste YouTube link...")
        analyze_btn = gr.Button("Run Analysis", variant="primary", elem_classes="analyze-btn")

    summary_html = gr.HTML("<p style='text-align:center;'>Awaiting link...</p>")
    
    with gr.Row():
        with gr.Column():
            chart_output = gr.Plot()
            download_output = gr.File(label="Download CSV Report")
        with gr.Column():
            table_output = gr.Dataframe(max_height=400)

    analyze_btn.click(
        analyze,
        inputs=url_input,
        outputs=[summary_html, chart_output, table_output, download_output]
    )

if __name__ == "__main__":
    # 🚀 CONFIG MOVED TO LAUNCH FOR GRADIO 6.0
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue"),
        css=custom_css
    )