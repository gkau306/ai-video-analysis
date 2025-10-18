# 🎥 AI Video Analysis Pipeline

A comprehensive AI-powered video analysis system that processes videos to extract transcription, detect objects, analyze sentiment, and generate question-answer pairs. Built for the Goldenset AI Intern position application.

## 🚀 Project Overview

This project implements a complete video analysis pipeline using OpenAI's GPT-4o models to process video content and extract meaningful insights. The system combines multiple AI capabilities including speech-to-text, computer vision, sentiment analysis, and natural language processing.

## 🏗️ Architecture & Approach

### Modular Design Philosophy
I approached this problem by breaking it down into distinct, reusable modules:

1. **`transcription.py`** - Handles audio extraction and speech-to-text conversion
2. **`object_detection.py`** - Analyzes video frames to detect visual objects
3. **`sentiment_analysis.py`** - Performs comprehensive sentiment analysis combining visual and textual data
4. **`qa_generation.py`** - Generates question-answer pairs from video content
5. **`main.py`** - Orchestrates the entire pipeline

### Key Design Decisions

#### 1. **Audio-First Transcription Approach**
- **Why**: OpenAI's Whisper API provides superior accuracy for speech-to-text
- **Implementation**: Extract audio from video using MoviePy, then transcribe using `gpt-4o-transcribe`
- **Benefit**: Higher accuracy than video-based transcription, especially for noisy audio

#### 2. **Efficient Object Detection Strategy**
- **Frame Sampling**: Extract only 5 evenly-distributed frames instead of processing every frame
- **Rate Limiting**: Implement exponential backoff and delays between API calls
- **Deduplication**: Clean and normalize object names to avoid duplicates
- **Why**: Balances accuracy with API cost and processing time

#### 3. **Hybrid Sentiment Analysis**
- **Visual Analysis**: Analyze video frames for mood, atmosphere, and emotional content
- **Textual Analysis**: Process transcription for sentiment and tone
- **Combined Scoring**: Weighted combination of visual and textual sentiment
- **Innovation**: This dual-approach provides more comprehensive sentiment understanding

#### 4. **Intelligent QA Generation**
- **Content-Aware**: Questions cover main topics, specific details, and implications
- **Difficulty Levels**: Generate questions ranging from factual to analytical
- **Validation**: Built-in validation ensures QA pairs meet quality standards

## 🤖 AI Usage Breakdown

### OpenAI Models Utilized

1. **GPT-4o Transcribe** (`gpt-4o-transcribe`)
   - **Purpose**: Audio transcription
   - **Usage**: Converting video audio to text
   - **Why**: Best-in-class accuracy for speech recognition

2. **GPT-4o Mini** (`gpt-4o-mini`)
   - **Purpose**: Object detection, sentiment analysis, QA generation
   - **Usage**: 
     - Analyzing video frames for object detection
     - Visual sentiment analysis of frames
     - Text sentiment analysis of transcriptions
     - Generating question-answer pairs
   - **Why**: Cost-effective while maintaining high quality for these tasks

### AI Integration Strategy

- **Rate Limiting**: Implemented delays and retry logic to handle API limits
- **Error Handling**: Comprehensive error handling for API failures
- **Efficiency**: Optimized API calls to minimize costs while maximizing accuracy
- **Validation**: Built-in validation for AI-generated content

## 📁 Project Structure

```
sandbox/
├── main.py                 # Main pipeline orchestrator
├── app.py                  # Flask API backend server
├── frontend.html           # Web interface for testing API
├── transcription.py        # Audio extraction & transcription
├── object_detection.py     # Visual object detection
├── sentiment_analysis.py   # Multi-modal sentiment analysis
├── qa_generation.py       # Question-answer pair generation
├── requirements.txt       # Dependencies
├── pytest.ini            # Test configuration
├── API_DOCS.md           # Complete API documentation
├── tests/                 # Comprehensive test suite
│   ├── test_transciption.py
│   ├── test_object_detection.py
│   ├── test_sentiment_qa.py
│   └── test_qa_generation.py
├── uploads/               # Temporary video uploads (auto-created)
├── results/               # Analysis results storage (auto-created)
└── README.md              # This file
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- OpenAI API key
- Video file to analyze

### Installation

1. **Clone/Download the project**
2. **Install dependencies**:
   ```bash
   pip install openai moviepy pillow numpy pytest
   ```

3. **Set up OpenAI API key**:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

4. **Run the analysis**:
   ```bash
   python main.py
   ```

## 🧪 Testing

The project includes comprehensive unit tests covering all modules:

```bash
# Run all tests
pytest

# Run specific test files
pytest tests/test_transcription.py
pytest tests/test_object_detection.py
pytest tests/test_sentiment_qa.py
pytest tests/test_qa_generation.py

# Run tests with verbose output
pytest -v

# Run tests and show coverage
pytest --cov=.
```

### Test Coverage
- **Transcription**: File handling, API failures, resource cleanup
- **Object Detection**: Frame extraction, rate limiting, error handling
- **Sentiment Analysis**: Visual/text analysis, aggregation, combination
- **QA Generation**: Input validation, API responses, content validation

## 📊 Output Format

The system generates a comprehensive JSON output:

```json
{
  "video_file": "AI_Intern_Project.mp4",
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
    "confidence": "medium"
  }
}
```

## 🎯 Key Features

### 1. **Robust Error Handling**
- Graceful handling of API failures
- Resource cleanup (video clips, temporary files)
- Comprehensive input validation

### 2. **Rate Limit Management**
- Exponential backoff for API retries
- Configurable delays between calls
- Efficient frame sampling to minimize API usage

### 3. **Multi-Modal Analysis**
- Combines visual and textual analysis
- Cross-validation between different AI models
- Comprehensive sentiment scoring

### 4. **Production-Ready Code**
- Comprehensive test suite
- Modular, maintainable architecture
- Clear documentation and error messages

## 🔧 Configuration Options

The main pipeline accepts several configuration parameters:

```python
analyze_video_pipeline(
    video_path="video.mp4",
    num_qa_pairs=5,        # Number of QA pairs to generate
    max_frames=5,          # Frames to analyze for visual tasks
    delay=2                # Delay between API calls (seconds)
)
```

## 🚀 Performance Optimizations

1. **Frame Sampling**: Only analyze 5 representative frames instead of all frames
2. **API Efficiency**: Use GPT-4o Mini for most tasks to reduce costs
3. **Rate Limiting**: Intelligent delays prevent API throttling
4. **Resource Management**: Automatic cleanup of temporary files and video clips

## 🎓 Areas for Improvement

### 1. **Enhanced Object Detection**
- **Current**: Basic object detection from sampled frames
- **Improvement**: Implement temporal consistency across frames
- **Benefit**: More accurate object tracking and detection

### 2. **Advanced Sentiment Analysis**
- **Current**: Simple positive/negative/neutral classification
- **Improvement**: Implement emotion detection (joy, anger, fear, etc.)
- **Benefit**: More nuanced understanding of video content

### 3. **Real-time Processing**
- **Current**: Batch processing of entire video
- **Improvement**: Stream processing for live video analysis
- **Benefit**: Enable real-time applications

### 4. **Cost Optimization**
- **Current**: Fixed frame sampling
- **Improvement**: Adaptive sampling based on video complexity
- **Benefit**: Better cost-performance ratio

### 5. **Enhanced QA Generation**
- **Current**: Generic question generation
- **Improvement**: Context-aware questions based on video type
- **Benefit**: More relevant and useful questions

### 6. **Scalability Improvements**
- **Current**: Single-threaded processing
- **Improvement**: Parallel processing for multiple videos
- **Benefit**: Handle larger workloads efficiently

## 🌐 Backend API

The project includes a complete Flask-based REST API for video analysis:

### 🚀 API Features
- **RESTful endpoints** for video upload and analysis
- **File upload handling** with validation and cleanup
- **Result storage** and retrieval by file ID
- **Error handling** with detailed error messages
- **CORS support** for frontend integration
- **Health checks** and status monitoring

### 📡 Key Endpoints
- `POST /analyze` - Upload and analyze video files
- `GET /result/<file_id>` - Retrieve analysis results
- `GET /download/<file_id>` - Download results as JSON
- `GET /health` - API health check
- `GET /status` - API statistics

### 🖥️ Frontend Interface
- **User-friendly HTML interface** (`frontend.html`)
- **Real-time progress** and status updates
- **Parameter configuration** (QA pairs, frames, delay)
- **JSON result display** with syntax highlighting

### 🛠️ API Usage
```bash
# Start the API server
python app.py

# Test with curl
curl -X POST -F "video=@video.mp4" -F "num_qa_pairs=5" http://localhost:5000/analyze
```

See `API_DOCS.md` for complete API documentation.

## 🔮 Future Enhancements

1. **Multi-language Support**: Extend transcription to multiple languages
2. **Custom Model Training**: Fine-tune models for specific domains
3. **Real-time Processing**: Stream processing for live video analysis
4. **Analytics Dashboard**: Visualize analysis results
5. **Database Integration**: Store results in a database
6. **Authentication**: Add user authentication and rate limiting

## 📝 Technical Decisions

### Why OpenAI APIs?
- **Reliability**: Industry-leading accuracy and reliability
- **Ease of Use**: Well-documented APIs with good Python support
- **Cost-Effectiveness**: Competitive pricing for the quality provided
- **Comprehensive**: Single provider for all AI capabilities needed

### Why This Architecture?
- **Modularity**: Easy to test, maintain, and extend
- **Scalability**: Each component can be optimized independently
- **Flexibility**: Easy to swap out components or add new features
- **Maintainability**: Clear separation of concerns

## 🏆 Conclusion

This project demonstrates a comprehensive understanding of AI integration, software architecture, and production-ready development practices. The modular design allows for easy extension and maintenance, while the comprehensive test suite ensures reliability. The innovative combination of visual and textual sentiment analysis showcases advanced AI application skills.

The system successfully processes videos to extract meaningful insights while maintaining efficiency and cost-effectiveness through intelligent API usage and optimization strategies.

---

**CodeSandbox Link**: [Your CodeSandbox Link Here]

**Email**: kia@goldenset.com  
**Subject**: SOT:AI:Gurleen_Kaur

---

*Built with ❤️ for the Goldenset AI Intern position*