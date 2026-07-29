# train_vgg16.py  (versi perbaikan)
# VGG-16 transfer learning untuk 6 tipe plastik.
# - Preprocessing BENAR untuk VGG-16: keras vgg16.preprocess_input (BUKAN /255).
# - Augmentasi flip+rotasi via numpy (tanpa scipy, tanpa unduhan).
# - Bottleneck features (base beku) -> latih head -> rakit model utuh.
# Output: model_vgg16.json + model_vgg16.h5 + labels_vgg16.json
# PENTING: main.py HARUS memakai preprocess_input juga (bukan /255) saat inferensi.
import os, json, glob, traceback
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.regularizers import l2

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '_vgg_train')
IMG = (300, 300)
STATUS = os.path.join(BASE, 'train_status.txt')

def log(m):
    print(m, flush=True)
    with open(STATUS, 'a', encoding='utf-8') as f:
        f.write(str(m) + "\n")

def aug(X, name):
    if name == 'orig':  return X
    if name == 'hflip': return X[:, :, ::-1, :]
    if name == 'vflip': return X[:, ::-1, :, :]
    if name == 'rot90': return np.rot90(X, 1, axes=(1, 2))
    if name == 'rot270':return np.rot90(X, 3, axes=(1, 2))
    return X

try:
    open(STATUS, 'w').close()
    log("START VGG16 (preprocess_input + augmentasi)")

    # 1) Muat gambar (uint8 0-255), split train/val per kelas
    classes = sorted([d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d))])
    log("CLASS ORDER: " + str(classes))
    rng = np.random.default_rng(42)
    Xtr_u8, ytr, Xva_u8, yva = [], [], [], []
    for idx, cls in enumerate(classes):
        imgs = []
        for fp in sorted(glob.glob(os.path.join(DATA, cls, '*'))):
            try:
                im = Image.open(fp).convert('RGB').resize(IMG)
                imgs.append(np.asarray(im, dtype='uint8'))
            except Exception:
                pass
        imgs = np.array(imgs, dtype='uint8')
        n = len(imgs); perm = rng.permutation(n); nval = max(1, int(round(n * 0.15)))
        vi, ti = perm[:nval], perm[nval:]
        for i in ti: Xtr_u8.append(imgs[i]); ytr.append(idx)
        for i in vi: Xva_u8.append(imgs[i]); yva.append(idx)
        log("  %-5s: %d (train %d / val %d)" % (cls, n, len(ti), len(vi)))
    Xtr_u8 = np.array(Xtr_u8, dtype='uint8'); Xva_u8 = np.array(Xva_u8, dtype='uint8')
    ytr = np.array(ytr); yva = np.array(yva)
    log("train %d | val %d" % (len(Xtr_u8), len(Xva_u8)))

    # 2) VGG-16 base beku
    base = VGG16(weights='imagenet', include_top=False, input_shape=(300, 300, 3))
    base.trainable = False
    log("VGG16 loaded")

    # 3) Bottleneck features + augmentasi (ekstraksi per-variasi agar hemat memori)
    log("Extract features (train, dengan augmentasi)...")
    Ftr_parts, ytr_parts = [], []
    for a in ['orig', 'hflip', 'vflip', 'rot90', 'rot270']:
        Xa = preprocess_input(aug(Xtr_u8, a).astype('float32'))
        Ftr_parts.append(base.predict(Xa, batch_size=16, verbose=0))
        ytr_parts.append(ytr)
        log("  + %s selesai" % a)
    Ftr = np.concatenate(Ftr_parts); ytr_aug = np.concatenate(ytr_parts)
    Xva = preprocess_input(Xva_u8.astype('float32'))
    Fva = base.predict(Xva, batch_size=16, verbose=0)
    log("features Ftr=%s Fva=%s" % (str(Ftr.shape), str(Fva.shape)))

    ytr_oh = keras.utils.to_categorical(ytr_aug, len(classes))
    yva_oh = keras.utils.to_categorical(yva, len(classes))

    # 4) Head (dibuat sekali, dipakai ulang di model utuh)
    gap = GlobalAveragePooling2D(); drop = Dropout(0.40)
    d1 = Dense(256, activation='relu')
    d2 = Dense(64, activation='relu', kernel_regularizer=l2(0.01))
    outL = Dense(len(classes), activation='softmax')
    fin = Input(shape=base.output_shape[1:])
    top = Model(fin, outL(d2(d1(drop(gap(fin))))))
    top.compile(optimizer=keras.optimizers.Adam(1e-3),
                loss='categorical_crossentropy', metrics=['accuracy'])
    es = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=20,
                                       restore_best_weights=True, mode='max')
    log("Train head...")
    h = top.fit(Ftr, ytr_oh, validation_data=(Fva, yva_oh),
                epochs=150, batch_size=32, verbose=2, callbacks=[es])
    log("BEST val_accuracy (head): %.4f" % max(h.history['val_accuracy']))

    # 5) Rakit model utuh (input = gambar sudah di-preprocess di luar)
    inp = Input(shape=(300, 300, 3))
    full = Model(inp, outL(d2(d1(drop(gap(base(inp)))))))

    # 6) Ekspor
    with open(os.path.join(BASE, 'model_vgg16.json'), 'w') as f:
        f.write(full.to_json())
    full.save_weights(os.path.join(BASE, 'model_vgg16.h5'))
    json.dump(classes, open(os.path.join(BASE, 'labels_vgg16.json'), 'w'))
    log("SAVED model_vgg16.json + model_vgg16.h5 + labels_vgg16.json")

    # 7) Self-test end-to-end + per-kelas (pada val)
    pred = np.argmax(full.predict(Xva, batch_size=16, verbose=0), axis=1)
    acc = float(np.mean(pred == yva))
    log("VAL accuracy (end-to-end): %.4f" % acc)
    for idx, cls in enumerate(classes):
        m = (yva == idx)
        if m.sum() > 0:
            log("   %-5s: %d/%d benar" % (cls, int((pred[m] == idx).sum()), int(m.sum())))
    log("DONE")
except Exception as e:
    log("ERROR: " + repr(e))
    log(traceback.format_exc())
