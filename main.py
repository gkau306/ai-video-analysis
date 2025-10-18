# -------------------------------------------------
# MAIN PIPELINE: Run full video analysis
# -------------------------------------------------
# Steps:
# 1️⃣ Transcribe video (speech → text)
# 2️⃣ Generate QA pairs from transcription
# 3️⃣ Detect visual objects in video
# 4️⃣ Analyze visual + textual sentiment
# 5️⃣ Combine everything into a JSON result
# -------------------------------------------------

import json
import time
import os

from transcription import transcribe_video
from qa_generation import generate_qa_pairs
from object_detection import detect_objects
from sentiment_analysis import analyze_video_complete

# -------------------------------------------------
# MAIN PIPELINE FUNCTION
# -------------------------------------------------

def analyze_video_pipeline(video_path: str, num_qa_pairs: int = 5, max_frames: int = 5, delay: int = 2):
    """
    Runs the full AI analysis pipeline on a video and returns a JSON result.

    Args:
        video_path (str): Path to the video file.
        num_qa_pairs (int): Number of QA pairs to generate from the transcription.
        max_frames (int): Number of frames to analyze for visual tasks.
        delay (int): Delay (seconds) between API calls to avoid rate limiting.

    Returns:
        dict: Complete analysis as a JSON-serializable dictionary.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    start_time = time.time()
    print("=" * 80)
    print("🎥 STARTING FULL VIDEO ANALYSIS PIPELINE")
    print("=" * 80)

    # -------------------------------------------------
    # Step 1: Transcribe video
    # -------------------------------------------------
    print("\n🗣️ STEP 1: Transcribing audio from video...")
    transcription_text = transcribe_video(video_path)
    print("✅ Transcription complete!\n")

    # -------------------------------------------------
    # Step 2: Generate QA pairs
    # -------------------------------------------------
    print("❓ STEP 2: Generating question–answer pairs...")
    qa_pairs = generate_qa_pairs(transcription_text, num_pairs=num_qa_pairs)
    print(f"✅ Generated {len(qa_pairs)} QA pairs.\n")

    # -------------------------------------------------
    # Step 3: Object detection
    # -------------------------------------------------
    print("🎯 STEP 3: Detecting objects in video...")
    detected_objects = detect_objects(video_path, max_frames=max_frames, delay_between_calls=delay)
    print(f"✅ Found {len(detected_objects)} unique objects.\n")

    # -------------------------------------------------
    # Step 4: Visual + text sentiment analysis
    # -------------------------------------------------
    print("💬 STEP 4: Running complete sentiment analysis...")
    sentiment_results = analyze_video_complete(
        video_path,
        transcription_text,
        max_frames=max_frames,
        delay=delay
    )
    print("✅ Sentiment analysis complete!\n")

    # -------------------------------------------------
    # Step 5: Combine results into JSON
    # -------------------------------------------------
    end_time = time.time()
    total_time = round(end_time - start_time, 2)

    final_output = {
        "video_file": os.path.basename(video_path),
        "processing_time_seconds": total_time,
        "transcription": transcription_text,
        "qa_pairs": qa_pairs,
        "detected_objects": detected_objects,
        "sentiment_analysis": sentiment_results,
    }

    print("=" * 80)
    print("✅ FULL ANALYSIS COMPLETE — JSON OUTPUT BELOW")
    print("=" * 80)
    print(json.dumps(final_output, indent=2))
    print("\n💾 You can save this JSON to a file or return it from an API.")
    print("=" * 80)

    return final_output


# -------------------------------------------------
# RUN SCRIPT DIRECTLY
# -------------------------------------------------
if __name__ == "__main__":
    video_path = "AI_Intern_Project.mp4"  # Replace with your .mp4 file
    result_json = analyze_video_pipeline(video_path)

    # Optionally save to file
    with open("analysis_output.json", "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2, ensure_ascii=False)

    print("\n📁 Results saved to analysis_output.json")

