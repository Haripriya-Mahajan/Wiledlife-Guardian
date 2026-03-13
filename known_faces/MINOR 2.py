import os
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
from sklearn.svm import SVC
import joblib

# ------------------------------------------------------------
# 1. CONFIG
# ------------------------------------------------------------
dataset_path = "RANGERS"   # <-- your dataset folder
device = torch.device("cpu")

# Load models
mtcnn = MTCNN(image_size=160, margin=10, device=device)
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Prepare storage
embeddings = []
labels = []

label_names = sorted(os.listdir(dataset_path))

print("Detected classes:", label_names)

# ------------------------------------------------------------
# 2. Loop through all folders
# ------------------------------------------------------------
for label_idx, person in enumerate(label_names):
    person_dir = os.path.join(dataset_path, person)

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            continue

        face = mtcnn(img)
        if face is None:
            continue

        emb = facenet(face.unsqueeze(0).to(device)).detach().cpu().numpy()
        embeddings.append(emb)
        labels.append(label_idx)

        print("Processed:", img_path)

# Convert to arrays
embeddings = np.vstack(embeddings)
labels = np.array(labels)

# ------------------------------------------------------------
# 3. Train SVM classifier
# ------------------------------------------------------------
clf = SVC(kernel="linear", probability=True)
clf.fit(embeddings, labels)

# ------------------------------------------------------------
# 4. SAVE MODEL + LABELS
# ------------------------------------------------------------
joblib.dump(clf, "ranger_face_model.pkl")
np.save("ranger_labels.npy", labels)
joblib.dump(label_names, "ranger_label_names.pkl")

print("\nTraining completed!")
print("Saved: ranger_face_model.pkl")
print("Saved: ranger_labels.npy")
print("Saved: ranger_label_names.pkl")
