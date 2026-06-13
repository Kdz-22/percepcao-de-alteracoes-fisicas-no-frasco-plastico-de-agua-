import cv2
import numpy as np
import tensorflow as tf
import time

# =========================
# CONFIGURAÇÕES
# =========================

MODEL_PATH = "template/modelo_garrafas.keras"

CLASSES = [
    "amassada",
    "garrafa_ok",
    "rotulo_torto",
    "sem_garrafa",
    "sem_rotulo",
    "sem_tampa",
    "tampa_errada"
]

IMG_SIZE = (224, 224)

THRESHOLD = 0.50

PREDICT_EVERY_N_FRAMES = 3
MAX_HISTORY = 10

# ROI para Full HD
ROI_W = 600
ROI_H = 900

# =========================
# CARREGA MODELO
# =========================

model = tf.keras.models.load_model(MODEL_PATH)

@tf.function
def predict_fast(img):
    return model(img, training=False)

# =========================
# WEBCAM
# =========================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

WINDOW_NAME = "Projeto VISC - Inspecao Inteligente"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1280,
    720
)

# =========================
# VARIÁVEIS
# =========================

frame_count = 0
historico = []

ultima_predicao = np.zeros(len(CLASSES))
tempo_ia = 0

fps = 0
prev_time = time.time()

status = "AGUARDANDO"
status_color = (0, 255, 255)

# =========================
# LOOP PRINCIPAL
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Efeito espelho
    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    # -------------------------
    # ROI CENTRALIZADA
    # -------------------------

    roi_x = max(0, (w - ROI_W) // 2)
    roi_y = max(0, (h - ROI_H) // 2)

    roi = frame[
        roi_y:min(roi_y + ROI_H, h),
        roi_x:min(roi_x + ROI_W, w)
    ]

    # -------------------------
    # PREDIÇÃO
    # -------------------------

    frame_count += 1

    if frame_count % PREDICT_EVERY_N_FRAMES == 0:

        rgb = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2RGB
        )

        img = cv2.resize(
            rgb,
            IMG_SIZE
        )

        img = img.astype(np.float32) / 255.0

        img = np.expand_dims(
            img,
            axis=0
        )

        inicio_ia = time.time()

        ultima_predicao = predict_fast(img)[0].numpy()

        tempo_ia = (
            time.time() - inicio_ia
        ) * 1000

        historico.append(
            ultima_predicao
        )

        if len(historico) > MAX_HISTORY:
            historico.pop(0)

    if len(historico) > 0:
        preds = np.mean(
            historico,
            axis=0
        )
    else:
        preds = ultima_predicao

    # -------------------------
    # RESULTADOS
    # -------------------------

    resultados = {
        classe: float(prob)
        for classe, prob in zip(
            CLASSES,
            preds
        )
    }

    defeitos = []

    for classe, prob in resultados.items():

        if classe in ["garrafa_ok", "sem_garrafa"]:
            continue

        if prob >= THRESHOLD:
            defeitos.append(
                (classe, prob)
            )

    defeitos.sort(
        key=lambda x: x[1],
        reverse=True
    )

    garrafa_ok_prob = resultados["garrafa_ok"]
    sem_garrafa_prob = resultados["sem_garrafa"]

    if sem_garrafa_prob >= THRESHOLD:
        status = "SEM GARRAFA"
        status_color = (0, 255, 255)
    elif len(defeitos) == 0 and garrafa_ok_prob >= THRESHOLD:
        status = "APROVADA"
        status_color = (0, 255, 0)
    else:
        status = "REPROVADA"
        status_color = (0, 0, 255)
    
    # -------------------------
    # PAINEL TRANSPARENTE
    # -------------------------

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (350, 280),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame
    )

    # -------------------------
    # ROI COLORIDA
    # -------------------------

    cv2.rectangle(
        frame,
        (roi_x, roi_y),
        (
            roi_x + ROI_W,
            roi_y + ROI_H
        ),
        status_color,
        3
    )

    cv2.putText(
        frame,
        "AREA DE INSPECAO",
        (roi_x, roi_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    # -------------------------
    # STATUS
    # -------------------------

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    y = 75
    
    if status == "SEM GARRAFA":
        cv2.putText(
            frame,
            "Nenhuma garrafa detectada",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        ) 
    elif status == "APROVADA":

        cv2.putText(
            frame,
            f"Garrafa OK ({garrafa_ok_prob*100:.1f}%)",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Defeitos detectados:",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        y += 35

        for defeito, prob in defeitos[:4]:

            texto = (
                f"{defeito.replace('_', ' ').upper()} "
                f"({prob*100:.1f}%)"
            )

            cv2.putText(
                frame,
                texto,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            bar_x = 10
            bar_y = y + 8

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + 220, bar_y + 14),
                (70, 70, 70),
                -1
            )

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (
                    bar_x + int(prob * 220),
                    bar_y + 14
                ),
                (0, 0, 255),
                -1
            )

            y += 45

    # -------------------------
    # FPS SUAVIZADO
    # -------------------------

    current_time = time.time()

    new_fps = 1 / max(
        current_time - prev_time,
        0.0001
    )

    fps = (
        0.9 * fps
        + 0.1 * new_fps
    )

    prev_time = current_time

    # -------------------------
    # INFORMAÇÕES EXTRAS
    # -------------------------

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, h - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"IA: {tempo_ia:.1f} ms",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # -------------------------
    # EXIBIÇÃO
    # -------------------------

    cv2.imshow(
        WINDOW_NAME,
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    
    top3 = sorted(
        resultados.items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    print(top3)

# =========================
# FINALIZAÇÃO
# =========================

cap.release()
cv2.destroyAllWindows()