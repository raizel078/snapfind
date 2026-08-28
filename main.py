from pathlib import Path

from sentence_transformers import SentenceTransformer
from frame_encode import Frame_encode


model = SentenceTransformer('clip-ViT-B-32')
video_file = Path('212511_medium.mp4')


Frame_encode(model, video_file).frame_vectorize()


