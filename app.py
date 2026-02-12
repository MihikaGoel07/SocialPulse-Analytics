from flask import Flask, render_template, request # type: ignore
from googleapiclient.discovery import build # type: ignore
from textblob import TextBlob # type: ignore
import re

app = Flask(__name__)

import os
API_KEY = os.getenv("AIzaSyBdKZGLgz_FLX-hsfanOoi1vY0jyhxndiQ")# type: ignore
def extract_video_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def get_comments(video_id, max_results=100):
    youtube = build("youtube", "v3", developerKey=API_KEY)

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=max_results,
        textFormat="plainText"
    )

    response = request.execute()

    comments = []
    for item in response["items"]:
        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        comments.append(comment)

    return comments

def analyze_sentiment(comments):
    results = []
    summary = {"Positive": 0, "Neutral": 0, "Negative": 0}

    for c in comments[:20]:
        polarity = TextBlob(c).sentiment.polarity
        if polarity > 0:
            sentiment = "Positive"
        elif polarity < 0:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"

        summary[sentiment] += 1
        results.append((c, sentiment))

    return results, summary

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        url = request.form.get("url")
        video_id = extract_video_id(url)

        if not video_id:
            return render_template("index.html", error="Invalid YouTube URL")

        try:
            comments = get_comments(video_id)
            analyzed_comments, summary = analyze_sentiment(comments)
            return render_template(
                "index.html",
                comments=analyzed_comments,
                summary=summary
            )

        except Exception as e:
            return render_template("index.html", error=str(e))

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

import gradio as gr  # type: ignore

def greet(name):
    return "Hello " + name

iface = gr.Interface(fn=greet, inputs="text", outputs="text")
iface.launch()
