from flask import Flask, render_template, request, redirect, send_file, flash
from werkzeug.utils import secure_filename
import os
import cv2
from datetime import datetime
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = "abhinav@METIS"

MODEL_STAGE_I = "Models/best1.pt"
MODEL_STAGE_II = "Models/best.pt"
TARGET_SIZE_STAGE_II = 256

# ---------- Utility ----------
def pad_image(img, target_size=TARGET_SIZE_STAGE_II):
    h, w = img.shape[:2]
    top = (target_size - h) // 2
    bottom = target_size - h - top
    left = (target_size - w) // 2
    right = (target_size - w - left)
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return padded, (top, bottom, left, right)

def remove_padding(img, padding_info):
    top, bottom, left, right = padding_info
    return img[top:img.shape[0]-bottom, left:img.shape[1]-right]

# ---------- Stage II ----------
def stage_ii_process(crops_folder, stage_ii_folder):
    """
    Runs Stage II detection on crops from Stage I.
    """
    padded_dir = os.path.join(stage_ii_folder, "padded")
    predictions_dir = os.path.join(stage_ii_folder, "predictions")
    results_dir = os.path.join(stage_ii_folder, "results")

    os.makedirs(padded_dir, exist_ok=True)
    os.makedirs(predictions_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    model = YOLO(MODEL_STAGE_II)
    padding_info = {}

    # Pad crops
    for label in os.listdir(crops_folder):
        label_path = os.path.join(crops_folder, label)
        if not os.path.isdir(label_path):
            continue

        padded_label_dir = os.path.join(padded_dir, label)
        os.makedirs(padded_label_dir, exist_ok=True)

        for filename in os.listdir(label_path):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(label_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            padded_img, pad_info = pad_image(img)
            cv2.imwrite(os.path.join(padded_label_dir, filename), padded_img)
            padding_info[f"{label}/{filename}"] = pad_info

    # Stage II detection
    for label in os.listdir(padded_dir):
        label_path = os.path.join(padded_dir, label)
        if not os.path.isdir(label_path):
            continue

        model.predict(
            source=label_path,
            imgsz=TARGET_SIZE_STAGE_II,
            save=True,
            project=predictions_dir,
            name=label,
            exist_ok=True
        )

    # Remove padding
    for label in os.listdir(predictions_dir):
        label_pred_dir = os.path.join(predictions_dir, label)
        if not os.path.isdir(label_pred_dir):
            continue

        results_label_dir = os.path.join(results_dir, label)
        os.makedirs(results_label_dir, exist_ok=True)

        for filename in os.listdir(label_pred_dir):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            pred_img_path = os.path.join(label_pred_dir, filename)
            pred_img = cv2.imread(pred_img_path)
            if pred_img is None:
                continue
            if f"{label}/{filename}" not in padding_info:
                continue
            unpadded_img = remove_padding(pred_img, padding_info[f"{label}/{filename}"])
            cv2.imwrite(os.path.join(results_label_dir, filename), unpadded_img)

    return results_dir

# ---------- Detection ----------
def detect_stage1(stage1_dir, stage1_annotated_dir):
    """
    Run YOLO Stage I detection and save annotated images separately.
    """
    model_stage_i = YOLO(MODEL_STAGE_I)
    model_stage_i.predict(
        source=stage1_dir,
        imgsz=640,
        conf=0.5,
        save=True,               # saves annotated images
        save_txt=True,
        save_conf=True,
        save_crop=True,
        project=stage1_annotated_dir,  # separate folder for Stage I outputs
        name="stage1",
        exist_ok=True
    )
    # Return path to the Stage I results (with crops)
    return os.path.join(stage1_annotated_dir, "stage1", "crops")

# ---------- Routes ----------
@app.route("/")
def uploader():
    # Show empty gallery initially
    return render_template("index.html", uploads=[])

@app.route("/upload", methods=["POST"])
def upload():
    # Create timestamped folder for this upload
    timestamp = datetime.now().strftime("%b-%d-%Y-%H-%M-%S")
    upload_dir = os.path.join("static/uploads", timestamp)
    os.makedirs(upload_dir, exist_ok=True)

    # Folder to store YOLO Stage I annotated outputs
    stage1_dir = os.path.join("static/uploads", timestamp + "_stage1")
    os.makedirs(stage1_dir, exist_ok=True)

    # Save original uploaded images
    original_dir = os.path.join(upload_dir, "original")
    os.makedirs(original_dir, exist_ok=True)
    files = request.files.getlist("files[]")
    for f in files:
        filename = secure_filename(f.filename)
        f.save(os.path.join(original_dir, filename))

    flash("File(s) successfully uploaded")

    # Run Stage I detection
    stage1_crops = detect_stage1(original_dir, stage1_dir)

    # Run Stage II detection if crops exist
    stage2_dir = os.path.join("static/uploads", timestamp + "_stage2")
    if os.path.exists(stage1_crops):
        stage_ii_process(stage1_crops, stage2_dir)

    # Collect images for display (original + Stage I + Stage II)
    uploads = []

    # Original images
    for root, dirs, files in os.walk(original_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                uploads.append(os.path.relpath(os.path.join(root, file), 'static'))

    # Stage I annotated images
    stage1_results_dir = os.path.join(stage1_dir, "stage1")  # YOLO saves annotated images here
    if os.path.exists(stage1_results_dir):
        for root, dirs, files in os.walk(stage1_results_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    uploads.append(os.path.relpath(os.path.join(root, file), 'static'))

    # Stage II results
    stage2_results_dir = os.path.join(stage2_dir, "results")
    if os.path.exists(stage2_results_dir):
        for root, dirs, files in os.walk(stage2_results_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    uploads.append(os.path.relpath(os.path.join(root, file), 'static'))

    return render_template("index.html", uploads=uploads)

@app.route('/return-files/<folder>/<filename>', methods=['GET'])
def return_file(folder, filename):
    path = os.path.join("static/uploads", folder, filename)
    try:
        return send_file(path)
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000,debug=False)

