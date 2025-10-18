# -------------------------------------------------
# Flask API Backend for Video Analysis Pipeline
# -------------------------------------------------

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import tempfile
import uuid
from werkzeug.utils import secure_filename
import traceback
from datetime import datetime

# Import your existing modules
from main import analyze_video_pipeline

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def cleanup_file(file_path):
    """Safely remove a file."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        print(f"Warning: Could not remove {file_path}: {e}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'Video Analysis API'
    })

@app.route('/analyze', methods=['POST'])
def analyze_video():
    """
    Main endpoint for video analysis.
    
    Expected request:
    - Method: POST
    - Content-Type: multipart/form-data
    - Body: video file + optional parameters
    
    Parameters:
    - video: Video file (required)
    - num_qa_pairs: Number of QA pairs to generate (optional, default: 5)
    - max_frames: Number of frames to analyze (optional, default: 5)
    - delay: Delay between API calls (optional, default: 2)
    """
    
    try:
        # Check if video file is present
        if 'video' not in request.files:
            return jsonify({
                'error': 'No video file provided',
                'message': 'Please upload a video file with the key "video"'
            }), 400
        
        video_file = request.files['video']
        
        if video_file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'message': 'Please select a video file to upload'
            }), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({
                'error': 'Invalid file type',
                'message': f'Allowed file types: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # Get optional parameters
        num_qa_pairs = int(request.form.get('num_qa_pairs', 5))
        max_frames = int(request.form.get('max_frames', 5))
        delay = int(request.form.get('delay', 2))
        
        # Validate parameters
        if num_qa_pairs < 1 or num_qa_pairs > 20:
            return jsonify({
                'error': 'Invalid num_qa_pairs',
                'message': 'num_qa_pairs must be between 1 and 20'
            }), 400
        
        if max_frames < 1 or max_frames > 20:
            return jsonify({
                'error': 'Invalid max_frames',
                'message': 'max_frames must be between 1 and 20'
            }), 400
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        filename = secure_filename(video_file.filename)
        file_extension = filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{file_id}.{file_extension}"
        
        # Save uploaded file
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        video_file.save(video_path)
        
        print(f"📁 Processing video: {unique_filename}")
        
        # Run the analysis pipeline
        result = analyze_video_pipeline(
            video_path=video_path,
            num_qa_pairs=num_qa_pairs,
            max_frames=max_frames,
            delay=delay
        )
        
        # Add API metadata
        result['api_info'] = {
            'file_id': file_id,
            'original_filename': filename,
            'uploaded_at': datetime.now().isoformat(),
            'parameters': {
                'num_qa_pairs': num_qa_pairs,
                'max_frames': max_frames,
                'delay': delay
            }
        }
        
        # Save result to file
        result_filename = f"{file_id}_result.json"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        
        import json
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        # Clean up uploaded video file
        cleanup_file(video_path)
        
        print(f"✅ Analysis complete for {unique_filename}")
        
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({
            'error': 'Invalid parameter',
            'message': str(e)
        }), 400
        
    except Exception as e:
        # Clean up files in case of error
        if 'video_path' in locals():
            cleanup_file(video_path)
        
        print(f"❌ Error processing video: {str(e)}")
        print(traceback.format_exc())
        
        return jsonify({
            'error': 'Processing failed',
            'message': 'An error occurred while processing the video',
            'details': str(e) if app.debug else 'Check server logs for details'
        }), 500

@app.route('/result/<file_id>', methods=['GET'])
def get_result(file_id):
    """
    Retrieve analysis result by file ID.
    
    Parameters:
    - file_id: The unique file ID returned from /analyze endpoint
    """
    try:
        result_filename = f"{file_id}_result.json"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        
        if not os.path.exists(result_path):
            return jsonify({
                'error': 'Result not found',
                'message': f'No analysis result found for file ID: {file_id}'
            }), 404
        
        import json
        with open(result_path, 'r', encoding='utf-8') as f:
            result = json.load(f)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': 'Failed to retrieve result',
            'message': str(e)
        }), 500

@app.route('/download/<file_id>', methods=['GET'])
def download_result(file_id):
    """
    Download analysis result as JSON file.
    
    Parameters:
    - file_id: The unique file ID returned from /analyze endpoint
    """
    try:
        result_filename = f"{file_id}_result.json"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        
        if not os.path.exists(result_path):
            return jsonify({
                'error': 'Result not found',
                'message': f'No analysis result found for file ID: {file_id}'
            }), 404
        
        return send_file(
            result_path,
            as_attachment=True,
            download_name=f"video_analysis_{file_id}.json",
            mimetype='application/json'
        )
        
    except Exception as e:
        return jsonify({
            'error': 'Failed to download result',
            'message': str(e)
        }), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Get API status and statistics."""
    try:
        # Count results
        results_count = len([f for f in os.listdir(app.config['RESULTS_FOLDER']) 
                           if f.endswith('.json')])
        
        return jsonify({
            'status': 'operational',
            'timestamp': datetime.now().isoformat(),
            'statistics': {
                'total_analyses': results_count,
                'max_file_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024),
                'supported_formats': list(ALLOWED_EXTENSIONS)
            }
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Failed to get status',
            'message': str(e)
        }), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({
        'error': 'File too large',
        'message': f'Maximum file size is {app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024)}MB'
    }), 413

if __name__ == '__main__':
    print("🚀 Starting Video Analysis API Server...")
    print("📡 Available endpoints:")
    print("  POST /analyze - Upload and analyze video")
    print("  GET /result/<file_id> - Get analysis result")
    print("  GET /download/<file_id> - Download result as JSON")
    print("  GET /health - Health check")
    print("  GET /status - API status and statistics")
    print("\n🔧 Configuration:")
    print(f"  Max file size: {app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)}MB")
    print(f"  Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"  Results folder: {app.config['RESULTS_FOLDER']}")
    print(f"  Supported formats: {', '.join(ALLOWED_EXTENSIONS)}")
    
    app.run(debug=True, host='0.0.0.0', port=5002)
