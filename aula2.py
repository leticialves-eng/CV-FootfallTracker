import cv2
import numpy as np

# --- Abrir vídeo ---
video = cv2.VideoCapture("escalator.mp4")

# Subtrator de fundo aprimorado
fgbg = cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=25, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

while True:
    ret, frame = video.read()
    if not ret:
        break

    # Redimensiona e converte pra escala de cinza
    frame = cv2.resize(frame, (1100, 720))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Aplica um desfoque maior para reduzir ruído de pixel
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # Subtrator de fundo: identifica movimento com base na diferença entre quadros
    mask = fgbg.apply(gray)

    # Remove sombras (pixels cinza)
    mask[mask == 127] = 0

    # Limpeza e junção de áreas próximas (melhorando os contornos das pessoas)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=3)

    # Encontra as regiões brancas (movimento)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filtra pequenas áreas (ruído) e destaca cada movimento detectado
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 700 < area < 5000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Area:{int(area)}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Mostra o resultado lado a lado: original e máscara binária
    combined = cv2.hconcat([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
    cv2.imshow("Detecção Aprimorada (Esquerda = Original / Direita = Máscara)", combined)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC
        break

video.release()
cv2.destroyAllWindows()
