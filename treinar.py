"""
Trabalho de IA - Rede Neural Artificial para classificação de flores
====================================================================

Treina uma rede neural convolucional (CNN) que reconhece 5 tipos de flores
a partir de uma foto: margarida, dente-de-leão, rosa, girassol e tulipa.

Técnica: Transfer Learning (aprendizado por transferência)
  - Base: MobileNetV2 pré-treinada no ImageNet (1,4 milhão de imagens)
  - Cabeça nova, treinada por nós:
        GlobalAveragePooling -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(5, Softmax)

Treinamento em 2 fases:
  1. Extração de características: base congelada, treina só a cabeça (lr = 1e-3)
  2. Ajuste fino (fine-tuning): libera as últimas camadas da base (lr = 1e-5)

Como rodar:
    python treinar.py

Saídas:
    modelo/modelo_flores.keras   -> modelo treinado (usado pelo app.py)
    modelo/classes.json          -> nomes das classes na ordem da saída da rede
    resultados/                  -> gráficos e métricas usados na apresentação
"""

import json
import os
import random
import tarfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # menos mensagens do TensorFlow

import matplotlib

matplotlib.use("Agg")  # gera os gráficos em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# 1. CONFIGURAÇÃO
# ---------------------------------------------------------------------------
CONFIG = {
    "semente": 42,                 # para os resultados serem reproduzíveis
    "tamanho_imagem": 224,         # a MobileNetV2 trabalha com 224 x 224 pixels
    "tamanho_lote": 32,            # imagens processadas por passo (batch size)
    "epocas_fase1": 10,            # máximo de épocas com a base congelada
    "epocas_fase2": 6,             # máximo de épocas de ajuste fino
    "taxa_aprendizado_fase1": 1e-3,
    "taxa_aprendizado_fase2": 1e-5,
    "camadas_liberadas_fase2": 30, # últimas camadas da MobileNetV2 que voltam a treinar
    "neuronios_camada_oculta": 128,
    "dropout": 0.3,
    "divisao": {"treino": 0.70, "validacao": 0.15, "teste": 0.15},
}

URL_DATASET = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"

# Nome em português de cada pasta do dataset (as pastas estão em inglês)
NOMES_PT = {
    "daisy": "Margarida",
    "dandelion": "Dente-de-leão",
    "roses": "Rosa",
    "sunflowers": "Girassol",
    "tulips": "Tulipa",
}

PASTA_BASE = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_BASE / "dados"
PASTA_MODELO = PASTA_BASE / "modelo"
PASTA_RESULTADOS = PASTA_BASE / "resultados"
PASTA_EXEMPLOS = PASTA_BASE / "exemplos"

# Cores dos gráficos (paleta azul do template UNIFEBE)
AZUL_ESCURO, AZUL, AZUL_CLARO, CINZA = "#012F63", "#009EE3", "#5CC6EF", "#5D7488"


def fixar_semente(semente):
    random.seed(semente)
    np.random.seed(semente)
    tf.random.set_seed(semente)


# ---------------------------------------------------------------------------
# 2. DADOS: download, divisão em treino/validação/teste e pipeline
# ---------------------------------------------------------------------------
def baixar_dataset():
    """Baixa o dataset 'TF Flowers' (3.670 fotos, 5 classes) se ainda não existir."""
    pasta = PASTA_DADOS / "flower_photos"
    if pasta.exists():
        return pasta
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    arquivo = PASTA_DADOS / "flower_photos.tgz"
    print("Baixando o dataset de flores (~220 MB)...")
    urllib.request.urlretrieve(URL_DATASET, arquivo)
    print("Extraindo...")
    with tarfile.open(arquivo) as tar:
        try:
            tar.extractall(PASTA_DADOS, filter="data")
        except TypeError:  # Python antigo, sem o parâmetro filter
            tar.extractall(PASTA_DADOS)
    arquivo.unlink()
    return pasta


def listar_imagens(pasta):
    classes = sorted(p.name for p in pasta.iterdir() if p.is_dir())
    caminhos, rotulos = [], []
    for indice, classe in enumerate(classes):
        for arquivo in sorted((pasta / classe).glob("*.jpg")):
            caminhos.append(str(arquivo))
            rotulos.append(indice)
    return classes, np.array(caminhos), np.array(rotulos)


def dividir(caminhos, rotulos, semente):
    """Divisão estratificada: cada classe aparece na mesma proporção nos 3 conjuntos."""
    div = CONFIG["divisao"]
    x_treino, x_resto, y_treino, y_resto = train_test_split(
        caminhos, rotulos, train_size=div["treino"], stratify=rotulos, random_state=semente
    )
    proporcao_val = div["validacao"] / (div["validacao"] + div["teste"])
    x_val, x_teste, y_val, y_teste = train_test_split(
        x_resto, y_resto, train_size=proporcao_val, stratify=y_resto, random_state=semente
    )
    return (x_treino, y_treino), (x_val, y_val), (x_teste, y_teste)


def carregar_imagem(caminho, rotulo):
    tam = CONFIG["tamanho_imagem"]
    imagem = tf.io.decode_jpeg(tf.io.read_file(caminho), channels=3)
    imagem = tf.image.resize(imagem, (tam, tam))          # pixels continuam de 0 a 255
    return tf.cast(tf.round(imagem), tf.uint8), rotulo    # uint8 ocupa 4x menos memória


def criar_pipeline(caminhos, rotulos, embaralhar):
    ds = tf.data.Dataset.from_tensor_slices((caminhos, rotulos))
    ds = ds.map(carregar_imagem, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if embaralhar:
        ds = ds.shuffle(len(caminhos), seed=CONFIG["semente"], reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y))
    return ds.batch(CONFIG["tamanho_lote"]).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# 3. ARQUITETURA DA REDE
# ---------------------------------------------------------------------------
def construir_modelo(num_classes):
    tam = CONFIG["tamanho_imagem"]

    # Aumento de dados: variações aleatórias aplicadas só durante o treino,
    # para a rede não "decorar" as fotos (reduz overfitting).
    aumento = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="aumento_de_dados",
    )

    # Base convolucional pré-treinada no ImageNet, sem a camada de classificação original
    base = keras.applications.MobileNetV2(
        input_shape=(tam, tam, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False  # fase 1: base congelada

    entradas = keras.Input(shape=(tam, tam, 3), name="imagem_rgb")
    x = aumento(entradas)
    x = layers.Rescaling(1.0 / 127.5, offset=-1, name="normalizacao")(x)  # 0..255 -> -1..1
    x = base(x, training=False)  # mantém a BatchNorm da base em modo de inferência
    x = layers.GlobalAveragePooling2D(name="pooling_global")(x)           # 7x7x1280 -> 1280
    x = layers.Dense(CONFIG["neuronios_camada_oculta"], activation="relu", name="camada_oculta")(x)
    x = layers.Dropout(CONFIG["dropout"], name="dropout")(x)
    saidas = layers.Dense(num_classes, activation="softmax", name="saida_softmax")(x)

    modelo = keras.Model(entradas, saidas, name="classificador_flores")
    return modelo, base


def compilar(modelo, taxa):
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=taxa),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# ---------------------------------------------------------------------------
# 4. GRÁFICOS E RELATÓRIOS
# ---------------------------------------------------------------------------
def estilo_eixos(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#C9D6E2")
    ax.tick_params(colors=CINZA)
    ax.grid(axis="y", color="#EEF2F6", linewidth=1)
    ax.set_axisbelow(True)


def grafico_exemplos(classes, caminhos, rotulos, por_classe=4):
    fig, eixos = plt.subplots(por_classe, len(classes), figsize=(2.6 * len(classes), 2.6 * por_classe))
    rng = np.random.default_rng(CONFIG["semente"])
    for c, classe in enumerate(classes):
        escolhidos = rng.choice(caminhos[rotulos == c], por_classe, replace=False)
        for i, caminho in enumerate(escolhidos):
            ax = eixos[i, c]
            ax.imshow(plt.imread(caminho))
            ax.axis("off")
            if i == 0:
                ax.set_title(NOMES_PT[classe], fontsize=15, color=AZUL_ESCURO, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "exemplos_classes.png", dpi=110)
    plt.close(fig)


def grafico_distribuicao(classes, rotulos_por_conjunto):
    nomes = [NOMES_PT[c] for c in classes]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    base = np.zeros(len(classes))
    cores = {"Treino": AZUL_ESCURO, "Validação": AZUL, "Teste": AZUL_CLARO}
    for nome_conj, rot in rotulos_por_conjunto.items():
        contagem = np.bincount(rot, minlength=len(classes))
        ax.bar(nomes, contagem, bottom=base, color=cores[nome_conj], label=nome_conj,
               width=0.6, edgecolor="white", linewidth=2)
        base += contagem
    for i, total in enumerate(base):
        ax.text(i, total + 12, f"{int(total)}", ha="center", color=AZUL_ESCURO, fontsize=11, fontweight="bold")
    ax.set_ylabel("Número de imagens", color=CINZA)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    estilo_eixos(ax)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "distribuicao_classes.png", dpi=130)
    plt.close(fig)


def grafico_curvas(historico, epoca_inicio_fase2):
    epocas = np.arange(1, len(historico["accuracy"]) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.4))
    paineis = [
        ("Acurácia", "accuracy", "val_accuracy"),
        ("Perda (entropia cruzada)", "loss", "val_loss"),
    ]
    for ax, (titulo, chave_treino, chave_val) in zip(eixos, paineis):
        ax.plot(epocas, historico[chave_treino], color=AZUL_ESCURO, linewidth=2, marker="o", markersize=5, label="Treino")
        ax.plot(epocas, historico[chave_val], color=AZUL, linewidth=2, marker="o", markersize=5, label="Validação")
        ax.axvline(epoca_inicio_fase2 + 0.5, color=CINZA, linestyle="--", linewidth=1)
        ax.text(epoca_inicio_fase2 + 0.6, ax.get_ylim()[1], " ajuste fino →", va="top", color=CINZA, fontsize=10)
        ax.set_title(titulo, color=AZUL_ESCURO, fontsize=13, loc="left", fontweight="bold")
        ax.set_xlabel("Época", color=CINZA)
        ax.set_xticks(epocas)
        estilo_eixos(ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "curvas_treinamento.png", dpi=130)
    plt.close(fig)


def grafico_matriz_confusao(matriz, classes):
    nomes = [NOMES_PT[c] for c in classes]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#FFFFFF", "#CFE7F6", AZUL, AZUL_ESCURO])
    ax.imshow(matriz, cmap=cmap)
    limite = matriz.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, matriz[i, j], ha="center", va="center", fontsize=13,
                    color="white" if matriz[i, j] > limite else AZUL_ESCURO, fontweight="bold")
    ax.set_xticks(range(len(classes)), nomes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), nomes)
    ax.set_xlabel("Classe prevista pela rede", color=CINZA)
    ax.set_ylabel("Classe real", color=CINZA)
    ax.tick_params(colors=AZUL_ESCURO, length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "matriz_confusao.png", dpi=130)
    plt.close(fig)


def grafico_previsoes(modelo, classes, caminhos, rotulos, quantidade=10):
    rng = np.random.default_rng(7)
    indices = rng.choice(len(caminhos), quantidade, replace=False)
    fig, eixos = plt.subplots(2, quantidade // 2, figsize=(15, 7.6))
    for ax, i in zip(eixos.flat, indices):
        imagem, _ = carregar_imagem(caminhos[i], rotulos[i])
        prob = modelo.predict(tf.expand_dims(tf.cast(imagem, tf.float32), 0), verbose=0)[0]
        prevista = int(np.argmax(prob))
        acertou = prevista == rotulos[i]
        ax.imshow(imagem.numpy())
        ax.axis("off")
        ax.set_title(
            f"{NOMES_PT[classes[prevista]]} ({prob[prevista]:.0%})\nreal: {NOMES_PT[classes[rotulos[i]]]}",
            fontsize=11, color="#2E7D32" if acertou else "#C62828",
        )
    fig.tight_layout(h_pad=2.5)
    fig.savefig(PASTA_RESULTADOS / "previsoes_teste.png", dpi=110)
    plt.close(fig)


def copiar_exemplos(classes, caminhos, rotulos, por_classe=2):
    """Copia algumas fotos do conjunto de TESTE (nunca vistas no treino) para testar o app."""
    import shutil

    PASTA_EXEMPLOS.mkdir(exist_ok=True)
    for c, classe in enumerate(classes):
        for n, caminho in enumerate(caminhos[rotulos == c][:por_classe], start=1):
            destino = PASTA_EXEMPLOS / f"{classe}_{n}.jpg"
            shutil.copy(caminho, destino)


# ---------------------------------------------------------------------------
# 5. PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    inicio = time.time()
    fixar_semente(CONFIG["semente"])
    for pasta in (PASTA_MODELO, PASTA_RESULTADOS):
        pasta.mkdir(exist_ok=True)

    # --- Dados ---
    pasta_dataset = baixar_dataset()
    classes, caminhos, rotulos = listar_imagens(pasta_dataset)
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = dividir(caminhos, rotulos, CONFIG["semente"])
    print(f"\nClasses ({len(classes)}): {[NOMES_PT[c] for c in classes]}")
    print(f"Imagens: total={len(caminhos)} | treino={len(x_tr)} | validação={len(x_val)} | teste={len(x_te)}")

    grafico_exemplos(classes, caminhos, rotulos)
    grafico_distribuicao(classes, {"Treino": y_tr, "Validação": y_val, "Teste": y_te})
    copiar_exemplos(classes, x_te, y_te)

    ds_treino = criar_pipeline(x_tr, y_tr, embaralhar=True)
    ds_val = criar_pipeline(x_val, y_val, embaralhar=False)
    ds_teste = criar_pipeline(x_te, y_te, embaralhar=False)

    # --- Modelo ---
    modelo, base = construir_modelo(len(classes))
    modelo.summary()
    with open(PASTA_RESULTADOS / "resumo_modelo.txt", "w", encoding="utf-8") as f:
        modelo.summary(print_fn=lambda linha, **kw: f.write(linha + "\n"))

    parada_antecipada = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
    )

    # --- Fase 1: só a cabeça nova aprende ---
    print("\n=== FASE 1: extração de características (base congelada) ===")
    compilar(modelo, CONFIG["taxa_aprendizado_fase1"])
    h1 = modelo.fit(ds_treino, validation_data=ds_val, epochs=CONFIG["epocas_fase1"],
                    callbacks=[parada_antecipada])
    epocas_f1 = len(h1.history["loss"])

    # --- Fase 2: ajuste fino das últimas camadas da base ---
    print("\n=== FASE 2: ajuste fino (últimas camadas da MobileNetV2 liberadas) ===")
    base.trainable = True
    for camada in base.layers[: -CONFIG["camadas_liberadas_fase2"]]:
        camada.trainable = False
    compilar(modelo, CONFIG["taxa_aprendizado_fase2"])  # taxa 100x menor: ajustes delicados
    h2 = modelo.fit(ds_treino, validation_data=ds_val, epochs=epocas_f1 + CONFIG["epocas_fase2"],
                    initial_epoch=epocas_f1, callbacks=[parada_antecipada])

    historico = {k: h1.history[k] + h2.history[k] for k in h1.history}
    grafico_curvas(historico, epocas_f1)

    # --- Avaliação no conjunto de teste (imagens que a rede nunca viu) ---
    print("\n=== AVALIAÇÃO NO CONJUNTO DE TESTE ===")
    perda_teste, acuracia_teste = modelo.evaluate(ds_teste, verbose=0)
    y_prob = modelo.predict(ds_teste, verbose=0)
    y_prev = np.argmax(y_prob, axis=1)
    nomes = [NOMES_PT[c] for c in classes]
    relatorio_txt = classification_report(y_te, y_prev, target_names=nomes, digits=3)
    relatorio = classification_report(y_te, y_prev, target_names=nomes, output_dict=True)
    matriz = confusion_matrix(y_te, y_prev)
    print(relatorio_txt)
    print(f"Acurácia no teste: {acuracia_teste:.2%}  |  Perda no teste: {perda_teste:.4f}")

    grafico_matriz_confusao(matriz, classes)
    grafico_previsoes(modelo, classes, x_te, y_te)

    # --- Salvar modelo e métricas ---
    modelo.save(PASTA_MODELO / "modelo_flores.keras")
    with open(PASTA_MODELO / "classes.json", "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "nomes_pt": [NOMES_PT[c] for c in classes]}, f, ensure_ascii=False, indent=2)

    treinaveis = int(sum(np.prod(p.shape) for p in modelo.trainable_weights))
    total = int(modelo.count_params())
    metricas = {
        "acuracia_teste": round(float(acuracia_teste), 4),
        "perda_teste": round(float(perda_teste), 4),
        "melhor_acuracia_validacao": round(float(max(historico["val_accuracy"])), 4),
        "epocas_fase1": epocas_f1,
        "epocas_fase2": len(h2.history["loss"]),
        "imagens": {"total": int(len(caminhos)), "treino": int(len(x_tr)),
                    "validacao": int(len(x_val)), "teste": int(len(x_te))},
        "imagens_por_classe": {NOMES_PT[c]: int((rotulos == i).sum()) for i, c in enumerate(classes)},
        "parametros_total": total,
        "parametros_treinaveis_fase2": treinaveis,
        "por_classe": {n: {"precisao": round(relatorio[n]["precision"], 3),
                           "recall": round(relatorio[n]["recall"], 3),
                           "f1": round(relatorio[n]["f1-score"], 3)} for n in nomes},
        "matriz_confusao": matriz.tolist(),
        "historico": {k: [round(float(v), 4) for v in vals] for k, vals in historico.items()},
        "configuracao": CONFIG,
        "tempo_treinamento_min": round((time.time() - inicio) / 60, 1),
    }
    with open(PASTA_RESULTADOS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    with open(PASTA_RESULTADOS / "relatorio_classificacao.txt", "w", encoding="utf-8") as f:
        f.write(relatorio_txt)
        f.write(f"\nAcurácia no teste: {acuracia_teste:.2%}\n")

    print(f"\nModelo salvo em: {PASTA_MODELO / 'modelo_flores.keras'}")
    print(f"Gráficos e métricas em: {PASTA_RESULTADOS}")
    print(f"Tempo total: {metricas['tempo_treinamento_min']} min")


if __name__ == "__main__":
    main()
