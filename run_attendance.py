import cv2, torch, joblib, pandas as pd
from facenet_pytorch import InceptionResnetV1, MTCNN
from datetime import datetime
from train_emotions import SimpleCNN
from torchvision import transforms
from PIL import Image
import numpy as np

def main(roster_file, students_model, emotion_model, output):
    now = datetime.now()
    if not (now.hour == 9 and 30 <= now.minute <= 59):
        print("Attendance only allowed between 09:30 and 10:00")
        return

    mtcnn = MTCNN(image_size=160, margin=20)
    resnet = InceptionResnetV1(pretrained='vggface2').eval()
    clf = joblib.load(students_model)

    model = SimpleCNN()
    model.load_state_dict(torch.load(emotion_model))
    model.eval()
    transform = transforms.Compose([transforms.Grayscale(), transforms.Resize((48,48)), transforms.ToTensor()])

    roster = [line.strip() for line in open(roster_file)]
    records = {name: {"status":"Absent","first_seen":None,"last_seen":None,"last_emotion":None} for name in roster}

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret: break
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face = mtcnn(img)
        if face is not None:
            with torch.no_grad():
                emb = resnet(face.unsqueeze(0)).squeeze().numpy().reshape(1,-1)
                probs = clf.predict_proba(emb)[0]
                idx = np.argmax(probs)
                if probs[idx] > 0.6:
                    name = clf.classes_[idx]
                    crop = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    crop = cv2.resize(crop,(48,48))
                    X = transform(Image.fromarray(crop)).unsqueeze(0)
                    emo = torch.argmax(model(X)).item()
                    emotion = str(emo)
                    records[name]["status"] = "Present"
                    t = datetime.now().strftime("%H:%M:%S")
                    if records[name]["first_seen"] is None:
                        records[name]["first_seen"] = t
                    records[name]["last_seen"] = t
                    records[name]["last_emotion"] = emotion
        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    df = pd.DataFrame([{"name":n,**v} for n,v in records.items()])
    df.to_csv(output,index=False)
    print(f"Attendance saved to {output}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--roster', required=True)
    ap.add_argument('--students_model', required=True)
    ap.add_argument('--emotion_model', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    main(args.roster, args.students_model, args.emotion_model, args.output)
