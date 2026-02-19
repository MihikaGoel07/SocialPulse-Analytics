import gradio as gr
from transformers import pipeline
from googleapiclient.discovery import build
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import re
import os
import tempfile

# 1. SETUP & API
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

# 2. UTILITY FUNCTIONS (Must be defined before they are used in analyze)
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

# 3. MAIN LOGIC
def analyze(video_url):
    comments = get_comments(video_url)
    if not comments:
        return "⚠️ Error: Unable to fetch comments. Check URL or API Key.", None, None, None

    model = get_model()
    sentiments, detailed_results = [], []

    for comment in comments:
        # Avoid issues with empty strings and truncate long comments
        clean_comment = comment.strip()[:512]
        if not clean_comment:
            continue
            
        result = model(clean_comment)[0]
        label, score = result["label"], result["score"]

        # Professional Neutral Logic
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

    # Professional Donut Chart
    plt.rcParams['font.family'] = 'sans-serif'
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#ffffff') 
    colors = ['#2b6cb0', '#e53e3e', '#718096'] # Navy, Red, Gray
    ax.pie([pos, neg, neu], labels=["Positive", "Negative", "Neutral"], 
           autopct="%1.1f%%", startangle=140, colors=colors, pctdistance=0.82)
    
    centre_circle = plt.Circle((0,0), 0.70, fc='white')
    fig.gca().add_artist(centre_circle)
    ax.axis("equal")

    # Dataframe & Export
    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(temp_file.name, index=False)

    summary_html = f"""
    <div style='display: flex; justify-content: space-around; text-align: center; color: #2d3748; padding: 10px;'>
        <div><p style='color:#718096; margin:0;'>TOTAL</p><b>{total}</b></div>
        <div><p style='color:#2b6cb0; margin:0;'>POSITIVE</p><b>{pos}</b></div>
        <div><p style='color:#e53e3e; margin:0;'>NEGATIVE</p><b>{neg}</b></div>
        <div><p style='color:#718096; margin:0;'>NEUTRAL</p><b>{neu}</b></div>
    </div>
    """
    return summary_html, fig, df, temp_file.name

# 4. UI ARCHITECTURE
custom_css = """
body { background-color: #f7fafc; }
.header { text-align: center; padding: 20px; border-bottom: 1px solid #e2e8f0; }
"""

with gr.Blocks() as demo:
    gr.HTML(f"""
    <div class="header">
        <h1 style="color:#003366; font-size: 2.2em; font-weight: 800; margin-bottom: 0;">SocialPulse <span style="color:#2b6cb0;">AI</span></h1>
        <p style="color:#718096; margin-top: 5px;">Enterprise YouTube Sentiment Intelligence</p>
    </div>
    """)

    with gr.Row(variant="compact"):
        url_input = gr.Textbox(label="Video URL", placeholder="Paste link...", scale=4)
        analyze_btn = gr.Button("Analyze", variant="primary", scale=1)

    summary_area = gr.HTML("<p style='text-align:center; color:#cbd5e0;'>Ready for input...</p>")
    
    with gr.Row():
        with gr.Column(scale=1):
            chart_output = gr.Plot()
            download_output = gr.File(label="CSV Export")
        with gr.Column(scale=2):
            table_output = gr.Dataframe(max_height=450, interactive=False)

    analyze_btn.click(
        analyze,
        inputs=url_input,
        outputs=[summary_area, chart_output, table_output, download_output]
    )

if __name__ == "__main__":
    # GRADIO 6.0 REQUIREMENT: CSS and Theme go here!
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css
    )