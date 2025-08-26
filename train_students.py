import os, glob, torch, joblib
import numpy as np
from sklearn.svm import SVC
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image

def get_embedding(model, img_path, mtcnn):
    img = Image.open(img_path).convert('RGB')
    face = mtcnn(img)
    if face is None:
        return None
    with torch.no_grad():
        return model(face.unsqueeze(0)).squeeze().numpy()

def main(data_root, model_out):
    mtcnn = MTCNN(image_size=160, margin=20)
    model = InceptionResnetV1(pretrained='vggface2').eval()
    X, y = [], []
    for student in os.listdir(data_root):
        folder = os.path.join(data_root, student)
        for img_path in glob.glob(f"{folder}/*.jpg"):
            emb = get_embedding(model, img_path, mtcnn)
            if emb is not None:
                X.append(emb)
                y.append(student)
    clf = SVC(probability=True)
    clf.fit(X, y)
    joblib.dump(clf, model_out)
    print(f"Saved student model at {model_out}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--model_out', required=True)
    args = ap.parse_args()
    main(args.data_root, args.model_out)
