import os
import uuid
from typing import List

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from app.face_pipeline import cluster_faces_from_directory

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.post("/api/analyze")
def analyze() -> tuple:
    files = request.files.getlist("images")
    if not files or all(file.filename == "" for file in files):
        return jsonify({"error": "Please upload at least one image."}), 400

    session_id = uuid.uuid4().hex
    session_dir = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
    os.makedirs(session_dir, exist_ok=True)

    saved_paths: List[str] = []
    for uploaded_file in files:
        if uploaded_file.filename == "":
            continue
        filename = secure_filename(uploaded_file.filename)
        destination = os.path.join(session_dir, filename)
        uploaded_file.save(destination)
        saved_paths.append(destination)

    threshold = float(request.form.get("threshold", "0.18"))
    clusters = cluster_faces_from_directory(session_dir, threshold=threshold)

    return jsonify(
        {
            "session_id": session_id,
            "total_images": len(saved_paths),
            "clusters": clusters,
        }
    )


@app.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
