# 🚀 Video Analysis API Documentation

A RESTful API for analyzing videos using AI-powered transcription, object detection, sentiment analysis, and QA generation.

## 📡 Base URL
```
http://localhost:5000
```

## 🔗 Endpoints

### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00.000Z",
  "service": "Video Analysis API"
}
```

---

### 2. Analyze Video (Main Endpoint)
```http
POST /analyze
```

**Request:**
- **Content-Type:** `multipart/form-data`
- **Body:**
  - `video` (file, required): Video file (MP4, AVI, MOV, MKV, WMV, FLV)
  - `num_qa_pairs` (integer, optional): Number of QA pairs to generate (1-20, default: 5)
  - `max_frames` (integer, optional): Number of frames to analyze (1-20, default: 5)
  - `delay` (integer, optional): Delay between API calls in seconds (1-10, default: 2)

**Example using curl:**
```bash
curl -X POST \
  -F "video=@your_video.mp4" \
  -F "num_qa_pairs=5" \
  -F "max_frames=5" \
  -F "delay=2" \
  http://localhost:5000/analyze
```

**Response:**
```json
{
  "video_file": "your_video.mp4",
  "processing_time_seconds": 45.2,
  "transcription": "Complete video transcription...",
  "qa_pairs": [
    {
      "question": "What is the main topic?",
      "answer": "Detailed answer...",
      "difficulty": "easy"
    }
  ],
  "detected_objects": ["person", "car", "building", "tree"],
  "sentiment_analysis": {
    "overall_sentiment": "positive",
    "visual_sentiment": "positive",
    "text_sentiment": "neutral",
    "sentiments_agree": false,
    "confidence": "medium",
    "visual_analysis": {...},
    "text_analysis": {...},
    "summary": "Visual: positive, Text: neutral, Overall: positive"
  },
  "api_info": {
    "file_id": "uuid-here",
    "original_filename": "your_video.mp4",
    "uploaded_at": "2024-01-15T10:30:00.000Z",
    "parameters": {
      "num_qa_pairs": 5,
      "max_frames": 5,
      "delay": 2
    }
  }
}
```

---

### 3. Get Analysis Result
```http
GET /result/{file_id}
```

**Parameters:**
- `file_id` (string, required): The unique file ID returned from the analyze endpoint

**Response:**
```json
{
  // Same structure as analyze endpoint response
}
```

---

### 4. Download Result
```http
GET /download/{file_id}
```

**Parameters:**
- `file_id` (string, required): The unique file ID returned from the analyze endpoint

**Response:**
- Downloads the analysis result as a JSON file

---

### 5. API Status
```http
GET /status
```

**Response:**
```json
{
  "status": "operational",
  "timestamp": "2024-01-15T10:30:00.000Z",
  "statistics": {
    "total_analyses": 42,
    "max_file_size_mb": 100,
    "supported_formats": ["mp4", "avi", "mov", "mkv", "wmv", "flv"]
  }
}
```

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables
```bash
export OPENAI_API_KEY="your-openai-api-key"
```

### 3. Start the Server
```bash
python app.py
```

The server will start on `http://localhost:5000`

### 4. Test with Frontend
Open `frontend.html` in your browser to test the API with a user-friendly interface.

## 📋 Error Responses

### 400 Bad Request
```json
{
  "error": "No video file provided",
  "message": "Please upload a video file with the key 'video'"
}
```

### 413 Payload Too Large
```json
{
  "error": "File too large",
  "message": "Maximum file size is 100MB"
}
```

### 500 Internal Server Error
```json
{
  "error": "Processing failed",
  "message": "An error occurred while processing the video",
  "details": "Specific error details (only in debug mode)"
}
```

## 🔧 Configuration

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key (required)

### File Limits
- **Max file size:** 100MB
- **Supported formats:** MP4, AVI, MOV, MKV, WMV, FLV
- **Upload folder:** `uploads/`
- **Results folder:** `results/`

### Processing Parameters
- **QA Pairs:** 1-20 (default: 5)
- **Max Frames:** 1-20 (default: 5)
- **Delay:** 1-10 seconds (default: 2)

## 🧪 Testing

### Using curl
```bash
# Test health endpoint
curl http://localhost:5000/health

# Test video analysis
curl -X POST \
  -F "video=@test_video.mp4" \
  -F "num_qa_pairs=3" \
  http://localhost:5000/analyze
```

### Using Python requests
```python
import requests

# Upload and analyze video
with open('video.mp4', 'rb') as f:
    files = {'video': f}
    data = {
        'num_qa_pairs': 5,
        'max_frames': 5,
        'delay': 2
    }
    response = requests.post('http://localhost:5000/analyze', files=files, data=data)
    result = response.json()
    print(result)
```

## 🔒 Security Notes

- Files are automatically cleaned up after processing
- Unique file IDs prevent conflicts
- File size limits prevent abuse
- Input validation on all parameters

## 📊 Performance

- Typical processing time: 30-120 seconds (depends on video length and parameters)
- Memory usage: Scales with video size
- Concurrent requests: Limited by OpenAI API rate limits

## 🐛 Troubleshooting

### Common Issues

1. **"No video file provided"**
   - Ensure you're using `multipart/form-data`
   - Check that the file field is named `video`

2. **"File too large"**
   - Reduce video file size or compress it
   - Maximum allowed: 100MB

3. **"Invalid file type"**
   - Use supported formats: MP4, AVI, MOV, MKV, WMV, FLV

4. **"Processing failed"**
   - Check OpenAI API key is set correctly
   - Ensure video file is not corrupted
   - Check server logs for detailed error information

### Debug Mode
Run the server with debug mode enabled:
```bash
export FLASK_DEBUG=1
python app.py
```

This will provide more detailed error messages in responses.
