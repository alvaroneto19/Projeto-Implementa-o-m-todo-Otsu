import cv2
import numpy as np
import matplotlib.pyplot as plt

def media_global(hist_norm):
    media = 0
    for i in range(256):
        media += i * hist_norm[i]
    return media

def media_classes(hist_norm, t):
    media_1 = 0
    sum_prob_1 = 0
    for i in range(t):
        media_1 += i * hist_norm[i]
        sum_prob_1 += hist_norm[i]
    if sum_prob_1 > 0:
        media_1 /= sum_prob_1

    media_2 = 0
    sum_prob_2 = 0
    for i in range(t, 256):
        media_2 += i * hist_norm[i]
        sum_prob_2 += hist_norm[i]
    if sum_prob_2 > 0:
        media_2 /= sum_prob_2

    return media_1, media_2

def prob(hist_norm, t):
    p1 = sum(hist_norm[:t])
    p2 = sum(hist_norm[t:])
    return p1, p2

def executar_teste(hist_norm, nome_saida):
    mg = media_global(hist_norm)
    th_otimo = 0
    max_var = -1
    for th in range(256):
        p1, p2 = prob(hist_norm, th)
        m1, m2 = media_classes(hist_norm, th)
        var = p1 * ((m1 - mg) ** 2) + p2 * ((m2 - mg) ** 2)
        if var > max_var:
            max_var = var
            th_otimo = th
    print(f"{nome_saida}: limiar ótimo = {th_otimo}")

def executar_teste_imagem(img, nome_saida):
  
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    hist_norm = hist.ravel() / (img_gray.shape[0] * img_gray.shape[1])


    mg = media_global(hist_norm)
    th_otimo = 0
    max_var = -1
    for th in range(256):
        p1, p2 = prob(hist_norm, th)
        m1, m2 = media_classes(hist_norm, th)
        var = p1 * ((m1 - mg) ** 2) + p2 * ((m2 - mg) ** 2)
        if var > max_var:
            max_var = var
            th_otimo = th

    plotar_histograma(hist_norm, f"{nome_saida}_histograma.png", f"Histograma - {nome_saida}", limiar=th_otimo)


    _, img_bw_manual = cv2.threshold(img_gray, th_otimo, 255, cv2.THRESH_BINARY)
    cv2.imwrite(f"{nome_saida}_bin_manual.png", img_bw_manual)

    th_cv, img_bw_cv = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imwrite(f"{nome_saida}_bin_cv.png", img_bw_cv)

    print(f"{nome_saida}: th manual = {th_otimo}, th OpenCV = {th_cv}")

def testar_metodo_otsu():

    hist1 = np.zeros(256)
    hist1[40:60] = np.linspace(0.01, 0.03, 20)  
    hist1[160:180] = np.linspace(0.03, 0.01, 20)  
    hist1 = hist1 / hist1.sum()  
    executar_teste(hist1, "T01_hist_ficticio_bom")

    hist2 = np.zeros(256)
    hist2[110:145] = np.exp(-0.5 * ((np.arange(110, 145) - 128)/6)**2)  # Distribuição gaussiana centrada no meio
    hist2 = hist2 / hist2.sum()  
    executar_teste(hist2, "T02_hist_ficticio_ruim")

    img1 = cv2.imread("../image/texto2.jpg", cv2.IMREAD_COLOR)
    executar_teste_imagem(img1, "Imagem que o metodo Otsu funciona melhor")

    img2 = cv2.imread("../image/texto3.jpg", cv2.IMREAD_COLOR)
    executar_teste_imagem(img2, "Imagem que o metodo Otsu nao funciona muito bem")


    plotar_histograma(hist1, "Histograma ficticio bom.png", "Histograma Fictício com Separação Clara")
    plotar_histograma(hist2, "Histograma fictcio ruim.png", "Histograma Fictício com Separação pessima")



def plotar_histograma(hist_norm, nome_arquivo, titulo, limiar=None):
    plt.figure()
    plt.title(titulo)
    plt.xlabel("Intensidade de pixel")
    plt.ylabel("Frequência normalizada")
    plt.plot(hist_norm, color='black')
    plt.xlim([0, 256])
    plt.grid(True)
    
    if limiar is not None:
        plt.axvline(x=limiar, color='red', linestyle='--', label=f'Limiar: {limiar}')
        plt.legend()

    plt.savefig(nome_arquivo)
    plt.close()




if __name__ == "__main__":
    testar_metodo_otsu()
