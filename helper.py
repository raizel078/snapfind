lazy from sentence_transformers import SentenceTransformer
lazy import cv2
lazy from PIL import Image
lazy from qdrant_client import QdrantClient
lazy from qdrant_client.models import PointStruct, VectorParams, Distance

# Importing assets
model = SentenceTransformer("/home/nowa/Desktop/Project/models/clip-ViT-B-32")
client = QdrantClient(path="./qdrant_db")

COLLECTION = "vector_data"

# Create the collection once (clip-ViT-B-32 -> 512-dim, cosine for CLIP)
if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )


def video_frame(video):
    cap = cv2.VideoCapture(video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    frame_count = 0
    frame_list = []
    interval = int(fps / 2)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_count / fps

        if frame_count % interval == 0:
            frame_list.append({
                "frame_number": frame_count,
                "timestamp": timestamp,
                "frame": frame,
            })

        frame_count += 1

    cap.release()
    return frame_list


def vectorize_frame(frames):
    points = []

    for item in frames:
        frame = item["frame"]
        timestamp = item["timestamp"]
        frame_number = item["frame_number"]

        # cv2 gives BGR numpy -> convert to RGB -> PIL, which CLIP expects
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        embedding = model.encode(image)

        points.append(
            PointStruct(
                id=frame_number,                     # int id (valid)
                vector=embedding.tolist(),
                payload={"timestamp": timestamp},    # your real output
            )
        )

    client.upsert(collection_name=COLLECTION, wait=True, points=points)