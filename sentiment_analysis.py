# -------------------------------------------------
# Visual Sentiment Analysis from Video Using OpenAI Vision
# Analyzes the VISUAL mood, atmosphere, and emotions in video frames
# -------------------------------------------------

import base64
import io
import os
import json
import time
from pathlib import Path
from openai import OpenAI
from moviepy.editor import VideoFileClip
from PIL import Image
import numpy as np

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =================================================
# Extract Representative Frames from Video
# =================================================

def extract_frames(video_path, max_frames=5):
    """
    Extracts frames evenly distributed across the video.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    print(f"🎞️ Extracting frames from {video_path}...")
    clip = VideoFileClip(str(path))
    duration = clip.duration
    frames = []

    # Calculate timestamps to extract frames evenly
    if duration <= max_frames:
        timestamps = list(range(int(duration)))
    else:
        timestamps = [duration * i / max_frames for i in range(max_frames)]

    for t in timestamps:
        frame = clip.get_frame(t)
        image = Image.fromarray(np.uint8(frame))
        frames.append(image)

    clip.close()
    print(f"✅ Extracted {len(frames)} frames")
    return frames


# =================================================
# Analyze Visual Sentiment of a Single Frame
# =================================================

def analyze_frame_visual_sentiment(image):
    """
    Analyzes the visual sentiment and mood of a single video frame.
    """
    # ✅ Handle empty or corrupt images safely
    if image.width == 0 or image.height == 0:
        return {"error": "Empty or invalid image frame"}

    # Convert image to base64
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    buffered.seek(0)
    img_base64 = base64.b64encode(buffered.read()).decode("utf-8")

    print("🎨 Analyzing visual sentiment of frame...")
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert in visual analysis and emotion recognition. Analyze the mood, atmosphere, and emotional content of images. Always respond with valid JSON only."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": """Analyze the visual sentiment and mood of this video frame.

Return JSON with this structure:
{
  "visual_sentiment": "positive/negative/neutral/mixed",
  "mood": "brief description",
  "atmosphere": "description",
  "facial_emotions": ["emotions or 'no faces visible'"],
  "body_language": "description or 'no people visible'",
  "color_mood": "description of color palette",
  "energy_level": "low/medium/high",
  "professionalism": "casual/moderate/professional"
}"""
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}
                        }
                    ]
                }
            ],
            max_tokens=250,
            temperature=0.3,
            response_format={"type": "json_object"}
        )

        result_text = response.choices[0].message.content.strip()
        result = json.loads(result_text)
        print("✅ Frame analysis complete")
        return result

    except Exception as e:
        print(f"❌ Error analyzing frame: {e}")
        return {"error": str(e)}


# =================================================
# Analyze Entire Video's Visual Sentiment
# =================================================

def analyze_video_visual_sentiment(video_path, max_frames=5, delay=2):
    """
    Analyzes the overall visual sentiment of a video by examining multiple frames.
    
    Args:
        video_path (str): Path to video file
        max_frames (int): Number of frames to analyze
        delay (int): Seconds to wait between API calls
    
    Returns:
        dict: Aggregated visual sentiment analysis
    """
    print("🎬 Starting video visual sentiment analysis...")
    
    # Extract frames
    frames = extract_frames(video_path, max_frames=max_frames)
    frame_analyses = []
    
    # Analyze each frame
    for idx, image in enumerate(frames):
        print(f"\n🖼️ Analyzing frame {idx + 1}/{len(frames)}...")
        result = analyze_frame_visual_sentiment(image)
        frame_analyses.append(result)
        
        # Add delay between API calls
        if idx < len(frames) - 1:
            print(f"⏸️ Waiting {delay}s...")
            time.sleep(delay)
    
    # Aggregate results
    print("\n🔄 Aggregating results from all frames...")
    aggregated = aggregate_frame_sentiments(frame_analyses)
    
    print("✅ Video visual sentiment analysis complete!")
    return aggregated


# =================================================
# Aggregate Sentiment from Multiple Frames
# =================================================

def aggregate_frame_sentiments(frame_analyses):
    """
    Combines sentiment analysis from multiple frames into overall assessment.
    """
    if not frame_analyses:
        return {"error": "No frame analyses to aggregate"}
    
    # Count sentiments
    sentiments = [f.get('visual_sentiment', 'neutral') for f in frame_analyses if 'error' not in f]
    sentiment_counts = {
        'positive': sentiments.count('positive'),
        'negative': sentiments.count('negative'),
        'neutral': sentiments.count('neutral'),
        'mixed': sentiments.count('mixed')
    }
    
    # Determine overall sentiment
    max_sentiment = max(sentiment_counts, key=sentiment_counts.get)
    total = len(sentiments)
    confidence = sentiment_counts[max_sentiment] / total if total > 0 else 0
    
    # Collect moods and atmospheres
    moods = [f.get('mood', '') for f in frame_analyses if 'error' not in f]
    atmospheres = [f.get('atmosphere', '') for f in frame_analyses if 'error' not in f]
    
    # Collect energy levels
    energy_levels = [f.get('energy_level', '') for f in frame_analyses if 'error' not in f]
    energy_counts = {
        'high': energy_levels.count('high'),
        'medium': energy_levels.count('medium'),
        'low': energy_levels.count('low')
    }
    dominant_energy = max(energy_counts, key=energy_counts.get) if energy_counts else 'medium'
    
    return {
        "overall_visual_sentiment": max_sentiment,
        "confidence": round(confidence, 2),
        "sentiment_distribution": sentiment_counts,
        "total_frames_analyzed": len(frame_analyses),
        "dominant_energy_level": dominant_energy,
        "common_moods": list(set(moods)),
        "atmospheres": list(set(atmospheres)),
        "frame_by_frame": frame_analyses
    }


# =================================================
# Combined Analysis: Visual + Text Sentiment
# =================================================

def analyze_video_complete(video_path, transcription, max_frames=5, delay=2):
    """
    Complete video sentiment analysis combining:
    1. Visual sentiment from video frames
    2. Text sentiment from transcription
    
    Args:
        video_path (str): Path to video file
        transcription (str): Video transcription text
        max_frames (int): Number of frames to analyze
        delay (int): Delay between API calls
    
    Returns:
        dict: Complete sentiment analysis
    """
    print("=" * 70)
    print("🎥 COMPLETE VIDEO SENTIMENT ANALYSIS")
    print("=" * 70)
    
    # Analyze visual sentiment
    print("\n📹 STEP 1: Analyzing visual sentiment...")
    visual_analysis = analyze_video_visual_sentiment(video_path, max_frames, delay)
    
    # Analyze text sentiment
    print("\n📝 STEP 2: Analyzing transcription sentiment...")
    text_analysis = analyze_text_sentiment(transcription)
    
    # Combine results
    print("\n🔄 STEP 3: Combining visual and text analysis...")
    combined = combine_sentiment_analyses(visual_analysis, text_analysis)
    
    print("\n✅ Complete analysis finished!")
    return combined


def analyze_text_sentiment(transcription):
    """
    Analyzes sentiment from transcription text.
    """
    if not transcription or len(transcription.strip()) < 10:
        return {"error": "Transcription too short"}
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a sentiment analysis expert. Respond with valid JSON only."
                },
                {
                    "role": "user",
                    "content": f"""Analyze the sentiment of this transcription.

TRANSCRIPTION:
{transcription}

Return JSON:
{{
  "text_sentiment": "positive/negative/neutral/mixed",
  "confidence": 0.0-1.0,
  "tone": "description",
  "emotions": ["emotion1", "emotion2"]
}}"""
                }
            ],
            max_tokens=150,
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        result_text = response.choices[0].message.content.strip()
        return json.loads(result_text)
        
    except Exception as e:
        return {"error": str(e)}


def combine_sentiment_analyses(visual_analysis, text_analysis):
    """
    Combines visual and text sentiment into unified assessment.
    """
    visual_sentiment = visual_analysis.get('overall_visual_sentiment', 'neutral')
    text_sentiment = text_analysis.get('text_sentiment', 'neutral')
    
    # Determine if they agree
    agreement = visual_sentiment == text_sentiment
    
    # Overall sentiment (weighted average)
    sentiment_map = {'positive': 1, 'neutral': 0, 'negative': -1, 'mixed': 0}
    visual_score = sentiment_map.get(visual_sentiment, 0)
    text_score = sentiment_map.get(text_sentiment, 0)
    combined_score = (visual_score + text_score) / 2
    
    if combined_score > 0.3:
        overall = "positive"
    elif combined_score < -0.3:
        overall = "negative"
    else:
        overall = "neutral"
    
    return {
        "overall_sentiment": overall,
        "visual_sentiment": visual_sentiment,
        "text_sentiment": text_sentiment,
        "sentiments_agree": agreement,
        "confidence": "high" if agreement else "medium",
        "visual_analysis": visual_analysis,
        "text_analysis": text_analysis,
        "summary": f"Visual: {visual_sentiment}, Text: {text_sentiment}, Overall: {overall}"
    }


# =================================================
# EXAMPLE USAGE
# =================================================

if __name__ == "__main__":
    video_path = "AI_Intern_Project.mp4"
    
    # Example 1: Visual sentiment only
    # print("\n" + "=" * 70)
    # print("EXAMPLE 1: Visual Sentiment Analysis Only")
    # print("=" * 70)
    # visual_result = analyze_video_visual_sentiment(
    #     video_path,
    #     max_frames=5,
    #     delay=2
    # )
    # print("\n📊 VISUAL SENTIMENT RESULTS:")
    # print(json.dumps(visual_result, indent=2))
    
    # Example 2: Combined analysis (if you have transcription)
    # Uncomment and add your transcription:
    sample_transcription = "Your video transcription here..."
    
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Complete Analysis (Visual + Text)")
    print("=" * 70)
    complete_result = analyze_video_complete(
        video_path,
        sample_transcription,
        max_frames=5,
        delay=2
    )
    print("\n📊 COMPLETE ANALYSIS RESULTS:")
    print(json.dumps(complete_result, indent=2))
    
    print("\n" + "=" * 70)
    print("💡 TIP: For best results, analyze both visual and text sentiment!")
    print("=" * 70)