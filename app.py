import gradio as gr
from transformers import pipeline
from googleapiclient.discovery import build
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import re

# 🔑 Add your YouTube API key
API_KEY = "AIzaSyBdKZGLgz_FLX-hsfanOoi1vY0jyhxndiQ"

# 🤖 Load HuggingFace Sentiment Model
sentiment_pipeline = pipeline("sentiment-analysis")

# Extract video ID
def extract_video_id(url):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(regex, url)
    return match.group(1) if match else None

# Fetch YouTube comments
def get_comments(video_url):
    video_id = extract_video_id(video_url)
    if not video_id:
        return []

    youtube = build("youtube", "v3", developerKey=API_KEY)

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=50,
        textFormat="plainText"
    )

    response = request.execute()

    comments = []
    for item in response["items"]:
        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        comments.append(comment)

    return comments

# Analyze Comments
def analyze(video_url):
    comments = get_comments(video_url)

    if not comments:
        return "Invalid URL or No Comments Found", None, None

    sentiments = []
    detailed_results = []

    for comment in comments:
        result = sentiment_pipeline(comment[:512])[0]
        label = result["label"]

        if label == "POSITIVE":
            sentiments.append("Positive")
        elif label == "NEGATIVE":
            sentiments.append("Negative")
        else:
            sentiments.append("Neutral")

        detailed_results.append([comment, label, result["score"]])

    counts = Counter(sentiments)
    total = sum(counts.values())

    positive = counts.get("Positive", 0)
    negative = counts.get("Negative", 0)
    neutral = counts.get("Neutral", 0)

    sentiment_score = (positive - negative) / total if total > 0 else 0

    # 📊 Pie Chart
    labels = ["Positive", "Negative", "Neutral"]
    sizes = [positive, negative, neutral]

    fig, ax = plt.subplots()
    wedges, texts, autotexts = ax.pie(
        sizes,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    # 📋 Table
    df = pd.DataFrame(detailed_results, columns=["Comment", "Sentiment", "Confidence"])

    summary = f"""
✨ Total Comments: {total}

🌸 Positive: {positive}
💔 Negative: {negative}
😐 Neutral: {neutral}

📈 Sentiment Score = (Positive - Negative) / Total
Sentiment Score: {sentiment_score:.2f}
"""

    return summary, fig, df


# 🎨 Soft Feminine Professional Theme
custom_css = """
body {
    background: linear-gradient(to right, #fce4ec, #e1bee7);
    font-family: 'Poppins', sans-serif;
}
.gr-button {
    background: linear-gradient(to right, #ce93d8, #f48fb1);
    color: white;
    border-radius: 10px;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🌸 SocialPulse AI  
    ### Advanced YouTube Comment Sentiment Intelligence  
    Powered by HuggingFace Transformers
    """)

    url_input = gr.Textbox(
        label="Enter YouTube Video URL",
        placeholder="Paste YouTube link..."
    )

    analyze_btn = gr.Button("Analyze Now")

    summary_output = gr.Textbox(label="Sentiment Overview")
    chart_output = gr.Plot(label="Sentiment Distribution")
    table_output = gr.Dataframe(label="Detailed Comment Analysis")

    analyze_btn.click(
        analyze,
        inputs=url_input,
        outputs=[summary_output, chart_output, table_output]
    )

demo.launch()
