import gradio as gr
from transformers import pipeline
from googleapiclient.discovery import build
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import re
import os

# 🔐 Secure API Key (Set in HuggingFace Secrets)
API_KEY = os.getenv("YOUTUBE_API_KEY")

# Load model lazily (prevents startup crash)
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


# Extract video ID
def extract_video_id(url):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(regex, url)
    return match.group(1) if match else None


# Fetch YouTube comments
def get_comments(video_url):
    video_id = extract_video_id(video_url)
    if not video_id or not API_KEY:
        return []

    youtube = build("youtube", "v3", developerKey=API_KEY)

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=50,
        textFormat="plainText"
    )

    response = request.execute()

    comments = [
        item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        for item in response.get("items", [])
    ]

    return comments


# Analyze comments
def analyze(video_url):

    comments = get_comments(video_url)

    if not comments:
        return "Invalid URL, Missing API Key, or No Comments Found.", None, None

    model = get_model()

    sentiments = []
    detailed_results = []

    for comment in comments:
        result = model(comment[:512])[0]
        label = result["label"]
        score = result["score"]

        if score < 0.60:
            sentiments.append("Neutral")
        elif label == "POSITIVE":
            sentiments.append("Positive")
        else:
            sentiments.append("Negative")

        detailed_results.append([comment, label, round(score, 4)])

    counts = Counter(sentiments)
    total = sum(counts.values())

    positive = counts.get("Positive", 0)
    negative = counts.get("Negative", 0)
    neutral = counts.get("Neutral", 0)


    sentiment_score = (positive - negative) / total if total else 0

    # Pie Chart
    labels = ["Positive", "Negative", "Neutral"]
    sizes = [positive, negative, neutral]


    fig, ax = plt.subplots()
    ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90
    )
    ax.axis("equal")

    df = pd.DataFrame(
        detailed_results,
        columns=["Comment", "Sentiment", "Confidence"]
    )

    summary = f"""
✨ Total Comments: {total}

🌸 Positive: {positive}
💔 Negative: {negative}
😐 Neutral: {neutral}

📈 Sentiment Score = (Positive - Negative) / Total
Sentiment Score: {sentiment_score:.2f}
"""


    return summary, fig, df


# 🎨 Premium Soft Feminine Styling
# 🎨 Premium Soft Feminine Styling
custom_css = """
body {
    background: linear-gradient(to right, #f8bbd0, #f48fb1);
    font-family: 'Poppins', sans-serif;
}

/* Make all card text white */
.gr-box, 
.gr-panel, 
.gr-markdown, 
.gr-textbox, 
.gr-dataframe, 
.gr-html {
    color: white !important;
}

/* Optional: make headings white too */
h1, h2, h3, h4, h5, h6 {
    color: white !important;
}

/* Buttons */
.gr-button {
    background: linear-gradient(to right, #8e24aa, #d81b60);
    color: white !important;
    border-radius: 12px;
}
"""
span, p {
    color: white !important;
}



with gr.Blocks() as demo:
    demo.launch(css=custom_css)



    gr.Markdown("""
    <h1 style='font-weight:700;'>
        🌸 SocialPulse AI
    </h1>

    <h3 style='font-weight:500;'>
        Advanced YouTube Comment Sentiment Intelligence
    </h3>

    <p>
        Powered by HuggingFace Transformers
    </p>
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


if __name__ == "__main__":
    demo.launch()



