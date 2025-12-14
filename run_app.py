import subprocess
import time
import os
import sys

# Sesuaikan nama folder Anda di sini
BACKEND_FOLDER = "backend-squat-ai"  # Ganti sesuai nama folder backend Anda
FRONTEND_FOLDER = "frontend-squat-ai"  # Ganti sesuai nama folder frontend Anda


def run_flask():
    """Jalankan Flask API"""
    print("🚀 Starting Flask API...")
    backend_path = os.path.join(os.path.dirname(__file__), BACKEND_FOLDER)

    if not os.path.exists(backend_path):
        print(f"❌ Backend folder '{BACKEND_FOLDER}' tidak ditemukan!")
        return None

    app_file = os.path.join(backend_path, "app.py")
    return subprocess.Popen([sys.executable, app_file], cwd=backend_path)


def run_react():
    """Jalankan React development server"""
    print("🚀 Starting React frontend...")
    frontend_path = os.path.join(os.path.dirname(__file__), FRONTEND_FOLDER)

    if not os.path.exists(frontend_path):
        print(f"❌ Frontend folder '{FRONTEND_FOLDER}' tidak ditemukan!")
        return None

    # Check if package.json exists
    if not os.path.exists(os.path.join(frontend_path, "package.json")):
        print("❌ package.json tidak ditemukan di folder frontend!")
        return None

    return subprocess.Popen(["npm", "run", "dev"], cwd=frontend_path, shell=True)


def main():
    print("🏋️ AI Squat Trainer Launcher")
    print("=" * 50)
    print(f"📁 Backend folder: {BACKEND_FOLDER}")
    print(f"📁 Frontend folder: {FRONTEND_FOLDER}")
    print("=" * 50)

    # Start Flask
    flask_process = run_flask()
    if flask_process:
        print("✅ Flask API started")
        time.sleep(3)  # Wait for Flask to initialize

    # Start React
    react_process = run_react()
    if react_process:
        print("✅ React frontend started")

    if flask_process and react_process:
        print("\n📌 Aplikasi berjalan di:")
        print("   - Flask API: http://localhost:5000")
        print("   - React App: http://localhost:5173")
        print("\n⚠️  Tekan Ctrl+C untuk menghentikan kedua server")

        try:
            # Keep script running
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Shutting down...")
            if flask_process:
                flask_process.terminate()
            if react_process:
                react_process.terminate()
            print("✅ All servers stopped")
    else:
        print("\n❌ Gagal menjalankan aplikasi. Periksa struktur folder!")


if __name__ == "__main__":
    main()