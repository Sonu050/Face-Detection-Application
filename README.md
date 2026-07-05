# Face Identity Clustering App

A modern web app that groups portrait images by identity and assigns a confidence score to each image within a cluster.

## Features
- Upload one or more portrait images
- Detect faces and generate compact identity embeddings
- Cluster images that likely belong to the same person
- Display confidence scores for each match
- Ready for local development and deployment

## Local setup
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Deployment tips
- Use a server with enough CPU/RAM for image processing workloads.
- For larger datasets, consider a GPU-backed environment to speed up face analysis.
- Store uploads outside the container or in object storage for production use.
- Add authentication if you plan to expose the app publicly.
