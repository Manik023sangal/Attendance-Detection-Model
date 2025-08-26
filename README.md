# Attendance System (Face + Emotion)

This project marks student attendance between **09:30 - 10:00 IST** using face recognition and emotion detection.

## Steps
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare dataset under `dataset/students` and `dataset/emotions`
3. Train models:
   ```bash
   python train_students.py --data_root dataset/students --model_out models/students_id.joblib
   python train_emotions.py --data_root dataset/emotions --epochs 10 --model_out models/emotion_cnn.pt
   ```
4. Run attendance (time-gated):
   ```bash
   python run_attendance.py --roster roster.txt --students_model models/students_id.joblib --emotion_model models/emotion_cnn.pt --output attendance.csv
   ```
