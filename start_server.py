#!/usr/bin/env python3
"""
Simple server runner for AI Squat Trainer
No complex checks, just run the server
"""

import os
import sys


def main():
    print("🚀 Starting AI Squat Trainer Backend")
    print("=" * 40)

    # Create necessary directories
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    print("✅ Directories ready")

    # Import and run the Flask app
    try:
        from app import app
        print("✅ Flask app imported")
        print("🌐 Server starting at: http://127.0.0.1:5000")
        print("🏥 Health check: http://127.0.0.1:5000/health")
        print("⏹️  Press Ctrl+C to stop")
        print("-" * 40)

        # Run with debug mode for development
        app.run(
            host='127.0.0.1',
            port=5000,
            debug=True,
            use_reloader=True,
            threaded=True
        )

    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure all Python files are in the current directory")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()