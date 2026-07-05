import math
import os
from typing import List, Dict, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None

try:
    import face_recognition
except ImportError:  # pragma: no cover - optional dependency
    face_recognition = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependency
    Image = None

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))


def _vector_norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _normalize(values: Sequence[float]) -> List[float]:
    norm = _vector_norm(values)
    if norm == 0:
        return [0.0 for _ in values]
    return [float(value) / norm for value in values]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right:
        return 0.0
    left_norm = _normalize(left)
    right_norm = _normalize(right)
    return _dot_product(left_norm, right_norm)


def list_image_files(input_dir: str) -> List[str]:
    if not os.path.isdir(input_dir):
        return []

    image_paths: List[str] = []
    for root, _, files in os.walk(input_dir):
        for filename in sorted(files):
            if os.path.splitext(filename)[1].lower() in SUPPORTED_EXTENSIONS:
                image_paths.append(os.path.join(root, filename))
    return image_paths


def _fallback_embedding(image_path: str) -> Optional[List[float]]:
    if Image is None:
        return None

    try:
        image = Image.open(image_path).convert("L")
    except Exception:
        return None

    image = image.resize((24, 24))
    pixels = list(image.getdata())
    if not pixels:
        return None

    average = sum(pixels) / len(pixels)
    variance = sum((pixel - average) ** 2 for pixel in pixels) / len(pixels)
    return [average / 255.0, variance / 65025.0] + [pixel / 255.0 for pixel in pixels[:8]]


def _detect_face_embedding(image_path: str) -> Optional[List[float]]:
    if face_recognition is not None:
        try:
            image = face_recognition.load_image_file(image_path)
            face_locations = face_recognition.face_locations(image, model="hog")
            if not face_locations:
                return _fallback_embedding(image_path)

            largest_face = max(face_locations, key=lambda item: (item[2] - item[0]) * (item[1] - item[3]))
            encoding = face_recognition.face_encodings(image, known_face_locations=[largest_face], num_jitters=1)
            if encoding:
                return [float(value) for value in encoding[0]]
        except Exception:
            pass

    if cv2 is not None:
        try:
            image = cv2.imread(image_path)
            if image is None:
                return _fallback_embedding(image_path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
                    face_patch = gray[y : y + h, x : x + w]
                    face_patch = cv2.resize(face_patch, (24, 24), interpolation=cv2.INTER_AREA)
                    flat_patch = face_patch.flatten().astype(float).tolist()
                    return [value / 255.0 for value in flat_patch]
        except Exception:
            pass

    return _fallback_embedding(image_path)


def build_clusters_from_embeddings(
    embeddings: Sequence[Sequence[float]],
    image_paths: List[str],
    threshold: float = 0.18,
) -> List[Dict[str, object]]:
    if len(image_paths) == 0:
        return []

    embedding_list = [[float(value) for value in embedding] for embedding in embeddings]
    clusters: List[Dict[str, object]] = []

    for index, image_path in enumerate(image_paths):
        embedding = embedding_list[index]

        best_cluster_index: Optional[int] = None
        best_similarity = -1.0
        for cluster_index, cluster in enumerate(clusters):
            centroid = cluster["centroid"]
            similarity = _cosine_similarity(embedding, centroid)
            if similarity >= threshold and similarity > best_similarity:
                best_cluster_index = cluster_index
                best_similarity = similarity

        if best_cluster_index is None:
            clusters.append(
                {
                    "centroid": _normalize(embedding),
                    "members": [{"image_path": image_path, "confidence": 100}],
                }
            )
            continue

        cluster = clusters[best_cluster_index]
        members = cluster["members"]
        member_embeddings = [member["embedding"] for member in members if "embedding" in member]
        member_embeddings.append(embedding)
        centroid_values = []
        for position in range(len(member_embeddings[0])):
            centroid_values.append(sum(member_embedding[position] for member_embedding in member_embeddings) / len(member_embeddings))
        cluster["centroid"] = _normalize(centroid_values)

        confidence = int(round(max(0.0, min(100.0, (best_similarity + 1.0) / 2.0 * 100.0))))
        members.append({"image_path": image_path, "confidence": confidence, "embedding": embedding})

    result_clusters: List[Dict[str, object]] = []
    for cluster_index, cluster in enumerate(clusters, start=1):
        members = cluster["members"]
        sorted_members = sorted(members, key=lambda item: item["confidence"], reverse=True)
        result_clusters.append(
            {
                "cluster_id": f"Cluster {cluster_index}",
                "member_count": len(sorted_members),
                "members": [{"image_path": member["image_path"], "confidence": member["confidence"]} for member in sorted_members],
            }
        )

    return result_clusters


def cluster_faces_from_directory(input_dir: str, threshold: float = 0.18) -> List[Dict[str, object]]:
    image_paths = list_image_files(input_dir)
    embeddings: List[List[float]] = []
    valid_paths: List[str] = []

    for image_path in image_paths:
        embedding = _detect_face_embedding(image_path)
        if embedding is not None:
            embeddings.append(embedding)
            valid_paths.append(image_path)

    if not embeddings:
        return []

    return build_clusters_from_embeddings(embeddings, valid_paths, threshold=threshold)
