from io import BytesIO
lazy from sentence_transformers import SentenceTransformer
lazy from fastapi import FastAPI , File, UploadFile
lazy from PIL import Image
lazy from qdrant_client import QdrantClient

#assets
model = SentenceTransformer("/home/nowa/Desktop/Project/models/clip-ViT-B-32")
client = QdrantClient(path='./qdrant_db')


app = FastAPI()

@app.post('/uploadfile/')
async def create_upload_file(file:UploadFile):
    image = await file.read()
    rgb_img = Image.open(BytesIO(image)).convert("RGB")

    img_emb = model.encode(rgb_img)

    result = client.query_points(collection_name='vector_data', query=img_emb.tolist(), limit=5)

    timestamps = [p.payload['timestamp'] for p in result.points]
    return {'timestamps': timestamps}
