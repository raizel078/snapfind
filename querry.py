from PIL import Image
from fastapi import FastAPI, UploadFile
from io import BytesIO
from sentence_transformers import SentenceTransformer
import chromadb

# load once at startup /
model = SentenceTransformer('clip-ViT-B-32')
collection = chromadb.PersistentClient(path='vector_db').get_collection('frames')

app = FastAPI()

@app.post('/search')
async def search(file: UploadFile):
    data = await file.read()
    image = Image.open(BytesIO(data)).convert('RGB')
    encoding_img = model.encode(image)
    result = collection.query(
        query_embeddings=[encoding_img.tolist()],
        n_results=5
    )
    return {'timestamps': result['metadatas']}