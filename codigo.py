
# Inicialmente, instalar com o pip install opencv-python, que já contém o numpy 
# e o matplotlib dentro da venv
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Carrega a imagem de frutas
img = cv2.imread('frutas.jpg')

# Transforma a imagem em cinza
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Aplica um blur na imagem
img_blur = cv2.GaussianBlur(img_gray, (5,5), 0)

# Aplica um threshold na imagem
_, img_binaria = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Encontra os contornos na imagem binária
contornos, hierarquia = cv2.findContours(img_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print(f"Total de objetos encontrados: {len(contornos)}")
print("---------------------------")

# Cria uma cópia da imagem original para desenhar os contornos e características
resultado = img.copy()

# Itera sobre cada contorno encontrado e printa com os dados do objeto
for i, contorno in enumerate(contornos):
    area = cv2.contourArea(contorno)
    
    perimetro = cv2.arcLength(contorno, True)

    M = cv2.moments(contorno)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    else:
        cx, cy = 0, 0

    mask = np.zeros(img_gray.shape, np.uint8)
    cv2.drawContours(mask, [contorno], 0, 255, -1) 
    mean_val = cv2.mean(img, mask=mask) 

    cv2.drawContours(resultado, [contorno], -1, (0, 255, 0), 2)
    
    cv2.circle(resultado, (cx, cy), 3, (0, 0, 255), -1)
    
    cv2.putText(resultado, f"Obj {i+1}", (cx - 20, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    print(f"Objeto {i+1}:")
    print(f" - Área: {area:.2f}")
    print(f" - Perímetro: {perimetro:.2f}")
    print(f" - Centro: ({cx}, {cy})")
    print(f" - Cor média (B,G,R): ({mean_val[0]:.0f}, {mean_val[1]:.0f}, {mean_val[2]:.0f})")
    print("---------------------------")

# Exibe a imagem original e a imagem com os contornos e características
plt.figure(figsize=(15, 5))

plt.subplot(121)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Imagem Original")
plt.axis("off")

plt.subplot(122)
plt.imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB))
plt.title("Objetos Detectados e Características")
plt.axis("off")

plt.show()