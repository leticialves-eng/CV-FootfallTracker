import cv2
import numpy as np

# --- Variáveis globais para seleção manual da área ---
drawing = False
ix, iy, fx, fy = -1, -1, -1, -1
roi_defined = False

def draw_rectangle(event, x, y, flags, param):
    """
    Função callback do mouse para selecionar a área (ROI).
    """
    global ix, iy, fx, fy, drawing, roi_defined
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        fx, fy = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y
        roi_defined = True

# --- Abrir vídeo ---
video = cv2.VideoCapture("escalator.mp4")

# --- Configura o subtrator de fundo aprimorado ---
fgbg = cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=25, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# --- Lê primeiro frame para selecionar a ROI ---
ret, frame = video.read()
frame = cv2.resize(frame, (1100, 720))
clone = frame.copy()

cv2.namedWindow("Selecione a área da escada")
cv2.setMouseCallback("Selecione a área da escada", draw_rectangle)

while True:
    temp = frame.copy()
    if ix != -1 and fx != -1:
        cv2.rectangle(temp, (ix, iy), (fx, fy), (0, 255, 0), 2)
    cv2.imshow("Selecione a área da escada", temp)
    # Pressione ENTER para confirmar a área
    if cv2.waitKey(1) & 0xFF == 13 and roi_defined:
        break
cv2.destroyAllWindows()

# --- Normaliza as coordenadas da ROI ---
x, y, w, h = min(ix, fx), min(iy, fy), abs(fx - ix), abs(fy - iy)
linha_y = y + h // 2  # linha de contagem no meio da ROI

# --- Contador e parâmetros ---
contador = 0
font = cv2.FONT_HERSHEY_SIMPLEX
centros_previos = []

# --- Loop principal ---
while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1100, 720))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    mask = fgbg.apply(gray)
    mask[mask == 127] = 0  # remove sombras

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=3)

    roi = mask[y:y+h, x:x+w]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    novos_centros = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 700 < area < 5000:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            centro = (x + cx + cw // 2, y + cy + ch // 2)
            novos_centros.append(centro)
            cv2.rectangle(frame, (x + cx, y + cy), (x + cx + cw, y + cy + ch), (0, 255, 0), 2)
            cv2.circle(frame, centro, 4, (0, 0, 255), -1)

    # --- Verifica cruzamento da linha (contagem) ---
    for c in novos_centros:
        for p in centros_previos:
            if p[1] < linha_y <= c[1]:  # cruzou a linha de cima para baixo
                contador += 1
                break
    centros_previos = novos_centros

    # --- Visualização ---
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.line(frame, (x, linha_y), (x + w, linha_y), (0, 255, 255), 2)
    cv2.putText(frame, f"Pessoas: {contador}", (50, 80), font, 2, (0, 0, 255), 4)

    combined = cv2.hconcat([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
    cv2.imshow("Contagem de Pessoas", combined)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC
        break

video.release()
cv2.destroyAllWindows()
