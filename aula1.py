import cv2

cap = cv2.VideoCapture("escalator.mp4")   # abre o arquivo de vídeo
if not cap.isOpened():
    raise RuntimeError("Não foi possível abrir o vídeo.")

while True:
    ok, frame = cap.read()                # lê 1 quadro
    if not ok:                            # fim do vídeo
        break

    frame = cv2.resize(frame, (1100, 720))  # ajusta o tamanho para ficar leve
    cv2.imshow("Pré-visualização", frame)   # mostra o quadro

    # waitKey(30) ~ 33 fps aproximado; ESC (27) para sair
    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()