import os

DATA_DIR = r"C:\Users\sreep\OneDrive\Pictures\Desktop\PlantDiseaseDetector\data\unified\train"

classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])

print("Number of classes:", len(classes))
print("Classes:")
for c in classes:
    print(c)
