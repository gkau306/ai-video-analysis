# -------------------------------------------------
# Detects objects in a video using OpenAI GPT-4o Vision model
# With rate limiting and batching optimizations
# -------------------------------------------------

import base64
import io
import os
import time
from pathlib import Path
from openai import OpenAI
from moviepy.editor import VideoFileClip
from PIL import Image
import numpy as np

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# -------------------------------------------------
# 1️⃣ Extract frames from the video (FEWER frames)
# -------------------------------------------------
def extract_frames(video_path, max_frames=5):
    """
    Extracts a LIMITED number of frames evenly distributed across the video.
    This drastically reduces API calls.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    print(f"🎞️ Extracting frames from {video_path} ...")
    clip = VideoFileClip(str(path))
    duration = clip.duration
    frames = []

    # Handle zero or invalid duration
    if not duration or duration <= 0:
        clip.close()
        print("⚠️ Video has zero duration — no frames extracted.")
        return []

    # Calculate timestamps to extract frames evenly
    if duration <= max_frames:
        timestamps = list(range(int(duration)))
    else:
        timestamps = [duration * i / max_frames for i in range(max_frames)]

    for t in timestamps:
        try:
            frame = clip.get_frame(t)
            image = Image.fromarray(np.uint8(frame))
            frames.append(image)
        except Exception as e:
            print(f"⚠️ Failed to extract frame at {t}s: {e}")

    clip.close()
    print(f"✅ Extracted {len(frames)} frames (evenly distributed).")
    return frames


# -------------------------------------------------
# 2️⃣ Analyze frame with rate limiting
# -------------------------------------------------
def analyze_frame_with_openai(image, retry_delay=1):
    """
    Sends one video frame to GPT-4o Vision with automatic rate limit handling.
    Retries up to 3 times with exponential backoff.
    """
    if image.width == 0 or image.height == 0:
        raise ValueError("Empty or invalid image frame")

    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)  # Use JPEG for smaller size
    buffered.seek(0)
    img_base64 = base64.b64encode(buffered.read()).decode("utf-8")

    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"🧠 Analyzing frame (attempt {attempt + 1})...")
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert visual scene analyzer."},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "List all distinct objects visible in this image as simple nouns, separated by commas.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
                            },
                        ],
                    },
                ],
                max_tokens=150,  # Reduced token limit
            )

            objects_text = response.choices[0].message.content.strip()
            print("🧩 Detected:", objects_text[:100] + "...")
            return objects_text

        except Exception as e:
            if "rate_limit" in str(e).lower():
                # ✅ Sleep only if not the final retry
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)  # exponential backoff
                    print(f"⏳ Rate limit hit. Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    print("❌ Max retries reached, aborting.")
            else:
                print(f"❌ Error: {e}")
                raise

    raise Exception("Max retries exceeded")


# -------------------------------------------------
# 3️⃣ Combine detections with delay between calls
# -------------------------------------------------
def detect_objects(video_path, max_frames=5, delay_between_calls=2):
    """
    Main function to detect objects with:
    - Limited frame extraction (default 5 frames)
    - Delays between API calls to avoid rate limits
    """
    print("🎬 Starting efficient object detection...")
    frames = extract_frames(video_path, max_frames=max_frames)
    if not frames:
        print("⚠️ No frames extracted — returning empty list.")
        return []

    all_objects = []

    for idx, image in enumerate(frames):
        print(f"🖼️ Analyzing frame {idx + 1}/{len(frames)} ...")
        try:
            result = analyze_frame_with_openai(image)
            all_objects.append(result)
        except Exception as e:
            print(f"⚠️ Frame {idx + 1} failed: {e}")

        # Add delay between API calls (except after last frame)
        if idx < len(frames) - 1:
            print(f"⏸️ Waiting {delay_between_calls}s before next frame...")
            time.sleep(delay_between_calls)

    print("🧹 Cleaning up object names...")
    # ✅ Join with commas (fixes 'bus bus' issue)
    combined_text = ",".join(all_objects)
    unique_objects = list(
        set([
            word.strip().lower()
            for word in combined_text.replace("\n", ",").split(",")
            if len(word.strip()) > 1
        ])
    )

    print(f"🎯 Found {len(unique_objects)} unique objects")
    return unique_objects


# -------------------------------------------------
# 4️⃣ Run directly for testing
# -------------------------------------------------
if __name__ == "__main__":
    video_path = "AI_Intern_Project.mp4"
    
    # Configure based on video length:
    # - Short video (< 30s): max_frames=5, delay=1
    # - Medium video (30-120s): max_frames=8, delay=2
    # - Long video (> 120s): max_frames=10, delay=3
    
    objects = detect_objects(
        video_path, 
        max_frames=5,  # Only analyze 5 frames instead of all
        delay_between_calls=2  # Wait 2 seconds between API calls
    )
    print("\n🎯 Objects detected in video:")
    for obj in sorted(objects):
        print(f"  - {obj}")
