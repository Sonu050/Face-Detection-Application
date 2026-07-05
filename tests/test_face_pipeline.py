from app.face_pipeline import build_clusters_from_embeddings


def test_clusters_same_person_are_grouped_together_and_different_people_split():
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.98, 0.02, 0.01],
        [0.0, 1.0, 0.0],
        [0.01, 0.99, 0.02],
    ]
    image_paths = [
        "img1.jpg",
        "img2.jpg",
        "img3.jpg",
        "img4.jpg",
    ]

    clusters = build_clusters_from_embeddings(embeddings, image_paths, threshold=0.15)

    assert len(clusters) == 2
    assert {member["image_path"] for member in clusters[0]["members"]} == {"img1.jpg", "img2.jpg"}
    assert {member["image_path"] for member in clusters[1]["members"]} == {"img3.jpg", "img4.jpg"}

    for cluster in clusters:
        for member in cluster["members"]:
            assert 0 <= member["confidence"] <= 100
