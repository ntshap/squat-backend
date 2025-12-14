from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
import base64
import tempfile
import os
from datetime import datetime
import json
import traceback

# Import modul yang sudah ada
from utils import get_mediapipe_pose
from enhanced_process_frame import EnhancedProcessFrame
from thresholds import get_thresholds_beginner, get_thresholds_pro
from calorie_calculator import CalorieCalculator

app = Flask(__name__)

# Configure CORS properly
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:*", "http://127.0.0.1:*"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
        "supports_credentials": True
    }
})

# Global variables untuk menyimpan state
sessions = {}


@app.route('/')
def home():
    """Test endpoint"""
    return jsonify({
        'status': 'OK',
        'message': 'AI Squat Trainer API is running'
    })


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint untuk frontend"""
    return jsonify({
        'status': 'healthy',
        'message': 'Server is running properly',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/test', methods=['GET'])
def test():
    """Test endpoint untuk check API"""
    return jsonify({
        'status': 'success',
        'message': 'API is working properly'
    })


@app.route('/analyze_frame', methods=['POST'])
def analyze_frame():
    """Endpoint untuk analisis frame real-time dari webcam"""
    try:
        # Debug: Print received data
        print("Received request to /analyze_frame")

        data = request.json
        if not data or 'image' not in data:
            print("Error: No image data received")
            return jsonify({'error': 'No image data received'}), 400

        image_data = data['image']
        session_id = data.get('session_id', 'default')
        mode = data.get('mode', 'Beginner')
        weight = data.get('weight', 70)

        print(f"Processing frame - Session: {session_id}, Mode: {mode}, Weight: {weight}")

        # Decode base64 image
        try:
            # Remove data URL prefix if present
            if 'base64,' in image_data:
                image_data = image_data.split('base64,')[1]

            image_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                print("Error: Failed to decode image")
                return jsonify({'error': 'Failed to decode image'}), 400

            print(f"Frame decoded successfully: {frame.shape}")

        except Exception as e:
            print(f"Error decoding image: {str(e)}")
            return jsonify({'error': f'Image decode error: {str(e)}'}), 400

        # Get atau create session
        if session_id not in sessions:
            print(f"Creating new session: {session_id}")
            thresholds = get_thresholds_beginner() if mode == 'Beginner' else get_thresholds_pro()
            sessions[session_id] = {
                'processor': EnhancedProcessFrame(thresholds=thresholds, flip_frame=True),
                'pose': get_mediapipe_pose()
            }
            sessions[session_id]['processor'].calorie_calculator.set_user_weight(weight)

        processor = sessions[session_id]['processor']
        pose = sessions[session_id]['pose']

        # Process frame
        try:
            processed_frame, feedback = processor.process(frame, pose)
            print("Frame processed successfully")
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            traceback.print_exc()
            return jsonify({'error': f'Frame processing error: {str(e)}'}), 500

        # Convert processed frame to base64
        try:
            _, buffer = cv2.imencode('.jpg', processed_frame)
            processed_image = base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            print(f"Error encoding processed frame: {str(e)}")
            return jsonify({'error': f'Frame encoding error: {str(e)}'}), 500

        # Get metrics from processor
        response = {
            'processed_image': f'data:image/jpeg;base64,{processed_image}',
            'feedback': feedback if feedback else 'Menganalisis...',
            'correct_squats': int(processor.state_tracker.get('SQUAT_COUNT', 0)),
            'incorrect_squats': int(processor.state_tracker.get('IMPROPER_SQUAT', 0)),
            'calories_burned': float(processor.state_tracker.get('TOTAL_CALORIES', 0.0)),
            'calories_per_rep': float(processor.state_tracker.get('CALORIES_PER_REP', 0.0)),
            'efficiency': float(processor.state_tracker.get('LAST_EFFICIENCY', 100.0)),
            'rep_count': int(processor.state_tracker.get('SQUAT_COUNT', 0)),
            'stage': str(processor.state_tracker.get('curr_state', 'up')).replace('None', 'up').replace('s1',
                                                                                                        'up').replace(
                's2', 'mid').replace('s3', 'down')
        }

        print("Response prepared successfully")
        return jsonify(response)

    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/analyze_video', methods=['POST'])
def analyze_video():
    """Endpoint untuk analisis video yang diupload"""
    try:
        # Get file dan parameters
        video_file = request.files['video']
        mode = request.form.get('mode', 'Beginner')
        weight = float(request.form.get('weight', 70))

        # Save uploaded file temporarily
        temp_input = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        video_file.save(temp_input.name)
        temp_input.close()

        # Setup processor
        thresholds = get_thresholds_beginner() if mode == 'Beginner' else get_thresholds_pro()
        processor = EnhancedProcessFrame(thresholds=thresholds)
        processor.calorie_calculator.set_user_weight(weight)
        pose = get_mediapipe_pose()

        # Open video
        cap = cv2.VideoCapture(temp_input.name)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Create output video
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_output.name, fourcc, fps, (width, height))

        # Process video
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame, _ = processor.process(frame, pose)
            out.write(processed_frame)

        # Cleanup
        cap.release()
        out.release()
        os.unlink(temp_input.name)

        # Prepare response
        response = {
            'correct_squats': processor.state_tracker['SQUAT_COUNT'],
            'incorrect_squats': processor.state_tracker['IMPROPER_SQUAT'],
            'accuracy': round((processor.state_tracker['SQUAT_COUNT'] /
                               max(1, processor.state_tracker['SQUAT_COUNT'] +
                                   processor.state_tracker['IMPROPER_SQUAT'])) * 100, 1),
            'calories_burned': round(processor.state_tracker['TOTAL_CALORIES'], 1),
            'download_url': f'/download_video/{os.path.basename(temp_output.name)}'
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/download_video/<filename>')
def download_video(filename):
    """Endpoint untuk download video hasil analisis"""
    try:
        filepath = os.path.join(tempfile.gettempdir(), filename)
        return send_file(filepath, as_attachment=True, download_name='analyzed_squat.mp4')
    except Exception as e:
        return jsonify({'error': str(e)}), 404


@app.route('/reset_session', methods=['POST'])
def reset_session():
    """Reset session untuk user tertentu"""
    try:
        data = request.json
        session_id = data.get('session_id', 'default')

        if session_id in sessions:
            del sessions[session_id]

        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("🚀 Starting AI Squat Trainer API...")
    print("📍 API will be available at: http://localhost:5000")
    print("📍 Health check: http://localhost:5000/health")
    print("📍 Test endpoint: http://localhost:5000/test")
    app.run(debug=True, port=5000)