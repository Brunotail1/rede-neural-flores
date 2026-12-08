"""
FlorIA - Identificador de flores por foto
=========================================

Aplicação web que usa a rede neural treinada em treinar.py.
O usuário envia uma foto (arquivo ou câmera) e recebe:
  - a espécie da flor e a confiança da rede,
  - a probabilidade de cada uma das 5 classes,
  - dicas de cultivo para aquela flor.

Cenário real: atendimento em floricultura / jardinagem. O cliente fotografa a
planta e o app identifica a espécie e mostra como cuidar dela. Cada
identificação fica registrada num histórico que pode ser baixado em CSV.

Como rodar:
    streamlit run app.py
"""

import csv
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

PASTA = Path(__file__).resolve().parent
ARQ_MODELO = PASTA / "modelo" / "modelo_flores.keras"
ARQ_CLASSES = PASTA / "modelo" / "classes.json"
ARQ_METRICAS = PASTA / "resultados" / "metricas.json"
PASTA_EXEMPLOS = PASTA / "exemplos"
TAMANHO = 224

# Informações exibidas junto com o resultado (chave = nome da pasta do dataset)
FLORES = {
    "daisy": {
        "nome": "Margarida",
        "cientifico": "Leucanthemum vulgare / Bellis perennis",
        "luz": "Sol pleno",
        "rega": "Moderada: solo úmido, sem encharcar",
        "dica": "Retire as flores murchas para estimular novas florações. Floresce na primavera e no verão.",
    },
    "dandelion": {
        "nome": "Dente-de-leão",
        "cientifico": "Taraxacum officinale",
        "luz": "Sol pleno a meia-sombra",
        "rega": "Pouca: tolera bem a seca",
        "dica": "Planta muito resistente e comum em gramados. Folhas e flores são comestíveis (PANC).",
    },
    "roses": {
        "nome": "Rosa",
        "cientifico": "Rosa spp.",
        "luz": "Sol pleno (pelo menos 6 horas por dia)",
        "rega": "Regular, direto no solo, sem molhar as folhas",
        "dica": "Pode após cada floração e aduba a cada 1 ou 2 meses. Folhas molhadas favorecem fungos.",
    },
    "sunflowers": {
        "nome": "Girassol",
        "cientifico": "Helianthus annuus",
        "luz": "Sol pleno",
        "rega": "Regular, com solo bem drenado",
        "dica": "Planta anual: floresce de 70 a 100 dias após o plantio. As sementes são comestíveis.",
    },
    "tulips": {
        "nome": "Tulipa",
        "cientifico": "Tulipa spp.",
        "luz": "Bastante claridade, sem sol forte da tarde",
        "rega": "Moderada: o bulbo apodrece se ficar encharcado",
        "dica": "O bulbo precisa de frio para florescer de novo. No Brasil, costuma ser vendida em vaso para um ciclo.",
    },
}

st.set_page_config(page_title="FlorIA - Identificador de Flores", page_icon="🌼", layout="wide")


def pct(valor):
    """0.9093 -> '90,9%' (formato brasileiro)."""
    return f"{valor * 100:.1f}%".replace(".", ",")


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando a rede neural...")
def carregar_modelo():
    import tensorflow as tf  # importado aqui para a página abrir mais rápido

    modelo = tf.keras.models.load_model(ARQ_MODELO)
    classes = json.loads(ARQ_CLASSES.read_text(encoding="utf-8"))["classes"]
    return modelo, classes


@st.cache_data
def carregar_metricas():
    if ARQ_METRICAS.exists():
        return json.loads(ARQ_METRICAS.read_text(encoding="utf-8"))
    return None


def preparar_imagem(imagem: Image.Image) -> np.ndarray:
    """Mesmo pré-processamento do treino: RGB, 224x224, pixels de 0 a 255."""
    import tensorflow as tf

    imagem = ImageOps.exif_transpose(imagem).convert("RGB")  # corrige fotos de celular giradas
    matriz = tf.image.resize(np.asarray(imagem), (TAMANHO, TAMANHO))
    return tf.round(matriz).numpy()[np.newaxis, ...]  # formato (1, 224, 224, 3)


def classificar(imagem: Image.Image):
    modelo, classes = carregar_modelo()
    probabilidades = modelo.predict(preparar_imagem(imagem), verbose=0)[0]
    ordem = np.argsort(probabilidades)[::-1]
    return [(classes[i], float(probabilidades[i])) for i in ordem]


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
if not ARQ_MODELO.exists():
    st.error("Modelo não encontrado. Rode primeiro `python treinar.py` para treinar a rede.")
    st.stop()

metricas = carregar_metricas()
if "historico" not in st.session_state:
    st.session_state.historico = []

with st.sidebar:
    st.header("Sobre o modelo")
    st.markdown(
        "**Rede:** CNN com *transfer learning* (MobileNetV2 + camada densa de 128 neurônios + saída softmax)\n\n"
        "**Classes:** Margarida, Dente-de-leão, Rosa, Girassol e Tulipa\n\n"
        "**Dataset:** TF Flowers, 3.670 fotos"
    )
    if metricas:
        st.metric("Acurácia no teste", f"{pct(metricas['acuracia_teste'])}")
        st.caption(f"Avaliada em {metricas['imagens']['teste']} fotos que a rede nunca viu no treino.")
    limiar = st.slider(
        "Confiança mínima", 0.30, 0.95, 0.60, 0.05,
        help="Abaixo desse valor o app avisa que não tem certeza da resposta.",
    )

st.title("🌼 FlorIA: identificador de flores")
st.write(
    "Tire ou envie uma foto de uma flor. A rede neural identifica a espécie entre "
    "**margarida, dente-de-leão, rosa, girassol e tulipa** e mostra como cuidar dela."
)

aba_arquivo, aba_camera, aba_exemplos = st.tabs(["📁 Enviar foto", "📷 Usar câmera", "🖼️ Fotos de exemplo"])
imagem, origem = None, None

with aba_arquivo:
    arquivo = st.file_uploader("Escolha uma imagem", type=["jpg", "jpeg", "png", "webp"])
    if arquivo is not None:
        imagem, origem = Image.open(arquivo), arquivo.name

with aba_camera:
    foto = st.camera_input("Aponte a câmera para a flor")
    if foto is not None:
        imagem, origem = Image.open(foto), "câmera"

with aba_exemplos:
    exemplos = sorted(PASTA_EXEMPLOS.glob("*.jpg")) if PASTA_EXEMPLOS.exists() else []
    if exemplos:
        st.caption("Fotos do conjunto de teste: a rede não as viu durante o treinamento.")
        escolha = st.selectbox(
            "Escolha uma foto", [e.name for e in exemplos], index=None, placeholder="Selecione uma foto",
            format_func=lambda n: f"{FLORES[n.rsplit('_', 1)[0]]['nome']} {n.rsplit('_', 1)[1][:-4]}"
            if n.rsplit('_', 1)[0] in FLORES else n,
        )
        if escolha:
            imagem, origem = Image.open(PASTA_EXEMPLOS / escolha), escolha
    else:
        st.info("Nenhuma foto de exemplo encontrada na pasta 'exemplos'.")

if imagem is not None:
    with st.spinner("Analisando a imagem..."):
        resultado = classificar(imagem)
    classe, confianca = resultado[0]
    info = FLORES[classe]

    st.divider()
    col_foto, col_resultado = st.columns([1, 1.3], gap="large")
    with col_foto:
        st.image(ImageOps.exif_transpose(imagem), caption=origem)

    with col_resultado:
        if confianca >= limiar:
            st.success(f"### {info['nome']}\nConfiança da rede: **{pct(confianca)}**")
        else:
            st.warning(
                f"### Talvez seja {info['nome']}\nConfiança de apenas **{pct(confianca)}**. "
                "A foto pode não ser de uma das 5 flores que a rede conhece, ou estar pouco nítida."
            )

        st.markdown("**Probabilidade de cada classe**")
        for nome_classe, prob in resultado:
            st.progress(prob, text=f"{FLORES[nome_classe]['nome']}: {pct(prob)}")

        st.markdown(f"#### Como cuidar: {info['nome']}")
        st.markdown(
            f"*{info['cientifico']}*\n\n"
            f"- ☀️ **Luz:** {info['luz']}\n"
            f"- 💧 **Rega:** {info['rega']}\n"
            f"- 💡 **Dica:** {info['dica']}"
        )

    # registra a identificação (evita duplicar quando a página recarrega)
    chave = (origem, classe, round(confianca, 4))
    if not st.session_state.historico or st.session_state.historico[-1]["_chave"] != chave:
        st.session_state.historico.append({
            "_chave": chave,
            "Data/hora": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "Imagem": origem,
            "Flor identificada": info["nome"],
            "Confiança": pct(confianca),
            "Confiável": "Sim" if confianca >= limiar else "Não",
        })

if st.session_state.historico:
    st.divider()
    st.subheader("Histórico de identificações")
    linhas = [{k: v for k, v in h.items() if k != "_chave"} for h in st.session_state.historico]
    st.dataframe(linhas, hide_index=True)
    saida = io.StringIO()
    escritor = csv.DictWriter(saida, fieldnames=list(linhas[0].keys()), delimiter=";")
    escritor.writeheader()
    escritor.writerows(linhas)
    st.download_button("Baixar histórico (CSV)", saida.getvalue().encode("utf-8-sig"),
                       file_name="historico_identificacoes.csv", mime="text/csv")

with st.expander("Como a rede foi treinada"):
    pasta_res = PASTA / "resultados"
    for arquivo, legenda in [
        ("curvas_treinamento.png", "Acurácia e perda por época (treino e validação)"),
        ("matriz_confusao.png", "Matriz de confusão no conjunto de teste"),
        ("exemplos_classes.png", "Exemplos de cada classe do dataset"),
    ]:
        if (pasta_res / arquivo).exists():
            st.image(str(pasta_res / arquivo), caption=legenda)
