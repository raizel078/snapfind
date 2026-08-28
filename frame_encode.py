import cv2
from PIL import Image
import chromadb


class Frame_encode:
    def __init__(self, model, video):
        self.model = model
        self.video = str(video)
        self.cap = cv2.VideoCapture(self.video)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps<=0:
            raise ValueError('video fps is zero')
        self.client = chromadb.PersistentClient(path='vector_db')
        self.collection = self.client.get_or_create_collection('frames')


    def frame_vectorize(self):
        if not self.cap.isOpened():
            print('video file could not be opened.')
            return
        frame_counter = 0
        step = int(self.fps//4)
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            if frame_counter % step ==0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                vector = self.model.encode(frame)
                time_stamp = str(float(frame_counter / self.fps))
                self.collection.add(
                    ids=str(frame_counter),
                    embeddings=vector.tolist(),
                    metadatas={'timestamp': time_stamp}
                )
            frame_counter += 1