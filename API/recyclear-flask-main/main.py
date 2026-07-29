from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np
from keras.models import model_from_json
from keras.applications.vgg16 import preprocess_input
import os
import json
import datetime
import mysql.connector
from google.cloud import storage
import random
import string

app = Flask(__name__)

# Kredensial GCP/DB/bucket dibaca dari environment variable, BUKAN di-hardcode.
# - Di App Engine, biarkan GOOGLE_APPLICATION_CREDENTIALS tidak di-set sama sekali
#   supaya default service account App Engine yang dipakai (ADC).
# - Untuk run lokal, set env var ini sebelum menjalankan `python main.py`.
DB_CONFIG = {
    'user': os.environ.get('DB_USER', ''),
    'password': os.environ.get('DB_PASSWORD', ''),
    'host': os.environ.get('DB_HOST', ''),
    'database': os.environ.get('DB_NAME', ''),
}
BUCKET_NAME = os.environ.get('CLOUD_STORAGE_BUCKET', '')

# Urutan label dimuat dari labels_vgg16.json (dibuat saat training) supaya SELALU
# cocok dengan output model dan tak pernah tertukar. Fallback ke urutan alfabetis.
try:
    with open('labels_vgg16.json', 'r') as _lf:
        CLASS_MAPPING = json.load(_lf)
except FileNotFoundError:
    CLASS_MAPPING = ['HDPE', 'LDPE', 'PET', 'PP', 'PS', 'PVC']

# Model AKTIF: VGG-16 (model_vgg16.*) -> sesuai arsitektur pada skripsi.
# Model lama InceptionV3 (model_recyclear.json + model_05-0.97.h5) TETAP tersimpan
# di folder sebagai cadangan; untuk memakainya lagi cukup ganti dua nama file berikut.
MODEL_JSON = 'model_vgg16.json'
MODEL_WEIGHTS = 'model_vgg16.h5'
with open(MODEL_JSON, 'r') as json_file:
    loaded_model_json = json_file.read()
loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights(MODEL_WEIGHTS)


def get_db_connection():
    """Buat koneksi baru tiap dipanggil (bukan 1 koneksi global) supaya
    tidak crash saat modul di-import dan tidak memakai koneksi basi/timeout."""
    return mysql.connector.connect(**DB_CONFIG)


def generate_random_string():
    # Pilih karakter alfabet dan angka secara acak sepanjang 4 karakter
    random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=4))
    return str(random_string)


def predict_image(image, user_id, image_name):
    # Preprocessing HARUS sama dengan training VGG-16: convert RGB -> resize 300x300
    # -> preprocess_input (gaya BGR mean-subtract), BUKAN /255.
    img = Image.open(image).convert('RGB').resize((300, 300))
    img_array = np.asarray(img, dtype='float32')
    img_array = preprocess_input(img_array)

    # Make prediction
    predictions = loaded_model.predict(np.expand_dims(img_array, axis=0))

    predicted_class_index = np.argmax(predictions)
    predicted_class = CLASS_MAPPING[predicted_class_index]
    confidence = predictions[0][predicted_class_index] * 100

    # Simpan hasil ke database HANYA jika konfigurasi DB tersedia (DB_HOST di-set).
    # Di lingkungan cloud tanpa MySQL (mis. Hugging Face Spaces), langkah ini dilewati
    # supaya prediksi tetap dikembalikan dan API tidak error 500.
    if DB_CONFIG.get('host'):
        try:
            conn = get_db_connection()
            try:
                cursor = conn.cursor()
                insert_query = (
                    "INSERT INTO predictions (image, class_image, confidence, user_id, created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s)"
                )
                data_to_insert = (image_name, predicted_class, confidence, user_id, datetime.datetime.now(), datetime.datetime.now())
                cursor.execute(insert_query, data_to_insert)
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            print("Lewati simpan ke DB:", e)

    return [predicted_class, confidence]


def upload_to_gcs(file, bucket_name, destination_blob_name):
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    file.seek(0)
    blob.upload_from_file(file, content_type='image/jpeg')


def handle_predict_request():
    if 'image' not in request.files:
        return jsonify({'error': 'No image found'}), 400

    user_id = request.form.get('user_id')
    if not user_id:
        return jsonify({'error': 'user_id is required'}), 400

    image = request.files['image']
    image_name = image.filename or 'upload.jpg'
    str_random = generate_random_string()
    destination_blob_name = (
        datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + str_random + image_name.replace(" ", "")
    )

    try:
        if BUCKET_NAME:
            upload_to_gcs(image, BUCKET_NAME, destination_blob_name)
            image.seek(0)
        result = predict_image(image, user_id, destination_blob_name)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    return jsonify({'class': result[0], 'confidence': str(result[1]) + '%'})


@app.route("/")
def welcome():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    return handle_predict_request()


@app.route("/api/predict", methods=["POST"])
def predict_api():
    return handle_predict_request()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=True)
