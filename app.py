import gradio as gr
from transformers import pipeline
from googleapiclient.discovery import build
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import re
import os
import tempfile

# 🔐 Load API key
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
    except Exception:
        return []

def analyze(video_url):
    comments = get_comments(video_url)
    if not comments:
        return "Error: Check URL or API Key.", None, None, None

    model = get_model()
    sentiments, detailed_results = [], []

    for comment in comments:
        # Truncate to 512 for DistilBERT limits
        result = model(comment[:512])[0]
        label, score = result["label"], result["score"]

        # 🧠 Neutral Logic: If confidence is low, categorize as Neutral
        if score < 0.65:
            final_sentiment = "Neutral"
        elif label == "POSITIVE":
            final_sentiment = "Positive"
        else:
            final_sentiment = "Negative"

        sentiments.append(final_sentiment)
        detailed_results.append([comment, final_sentiment, f"{score:.2%}"])

    counts = Counter(sentiments)
    total = len(sentiments)
    pos, neg, neu = counts.get("Positive", 0), counts.get("Negative", 0), counts.get("Neutral", 0)

    # Visualization
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#f8bbd0') 
    ax.pie([pos, neg, neu], labels=["Pos", "Neg", "Neu"], autopct="%1.1f%%", colors=['#2E7D32', '#C62828', '#546E7A'])
    ax.set_title("Sentiment Breakdown", color="#003366")

    # Create Dataframe & Temp CSV for Download
    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(temp_file.name, index=False)

    summary = f"📊 Total: {total} | Positive: {pos} | Negative: {neg} | Neutral: {neu}"
    
    return summary, fig, df, temp_file.name

# 🎨 CUSTOM STYLING
custom_css = """
body { background: #fce4ec; }
.dark-blue-text { color: #003366 !important; text-align: center; }
.gr-button-primary { background: #003366 !important; border: none !important; }
"""

with gr.Blocks(css=custom_css) as demo:
    gr.HTML("""
    <div style="text-align: center; padding: 10px;">
        <h1 style="color:#003366; font-size: 2.8em; margin-bottom:0;">🌸 SocialPulse AI</h1>
        <h3 style="color:#003366; font-weight:400; margin-top:5px;">Advanced YouTube Comment Sentiment Intelligence</h3>
        <p style="color:#003366; font-weight:bold; opacity: 0.8;">Powered by HuggingFace Transformers</p>
    </div>
    """)

    with gr.Row():
        url_input = gr.Textbox(label="YouTube URL", placeholder="Paste link...")
        analyze_btn = gr.Button("Analyze", variant="primary")

    summary_output = gr.Textbox(label="Summary")
    
    with gr.Row():
        chart_output = gr.Plot(label="Chart")
        table_output = gr.Dataframe(label="Results")

    # 📂 NEW DOWNLOAD COMPONENT
    download_output = gr.File(label="Download Full Report (CSV)")

    analyze_btn.click(
        analyze,
        inputs=url_input,
        outputs=[summary_output, chart_output, table_output, download_output]
    )

if __name__ == "__main__":
    demo.launch()