# FlorIA: Rede Neural para identificar flores

Trabalho de Inteligência Artificial: uma rede neural convolucional que reconhece
**5 tipos de flores** a partir de uma foto, aplicada num app web de identificação
de plantas para floriculturas e jardinagem.

| Classe | Pasta do dataset | Fotos |
|---|---|---|
| Margarida | `daisy` | 633 |
| Dente-de-leão | `dandelion` | 898 |
| Rosa | `roses` | 641 |
| Girassol | `sunflowers` | 699 |
| Tulipa | `tulips` | 799 |

Dataset: **TF Flowers** (3.670 fotos, licença Creative Commons, baixado automaticamente pelo `treinar.py`).

## Estrutura do projeto

```
rede-neural-flores/
├── treinar.py          # treina a rede e gera gráficos/métricas
├── app.py              # aplicação web (Streamlit) que usa o modelo treinado
├── requirements.txt    # bibliotecas necessárias
├── modelo/
│   ├── modelo_flores.keras   # rede já treinada (pronta para usar)
│   └── classes.json
├── resultados/         # gráficos e métricas do treinamento (usados nos slides)
└── exemplos/           # fotos de teste para demonstrar o app
```

## Como rodar (Windows)

Precisa de **Python 3.10 a 3.14** instalado (https://www.python.org/downloads/, marque
"Add Python to PATH" na instalação).

Abra o **Prompt de Comando** ou o **PowerShell** na pasta do projeto e rode:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> No PowerShell, se o `activate` der erro de permissão, rode antes:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 1. Abrir a aplicação (o modelo já vem treinado)

```bat
streamlit run app.py
```

O navegador abre em `http://localhost:8501`. Envie uma foto, use a câmera do
notebook ou escolha uma das fotos de exemplo.

### 2. Treinar a rede de novo (opcional)

```bat
python treinar.py
```

Baixa o dataset (~220 MB), treina em duas fases e sobrescreve `modelo/` e
`resultados/`. Leva cerca de 10 a 20 minutos num notebook comum, sem GPU.

## Como a rede funciona

**Transfer learning:** em vez de treinar do zero, aproveitamos a **MobileNetV2**, uma
rede convolucional já treinada pelo Google em 1,4 milhão de imagens do ImageNet.
Ela já sabe detectar bordas, texturas e formas; nós só ensinamos a ela as 5 flores.

```
Foto RGB 224x224
  → Aumento de dados (espelhar, girar, zoom, contraste: só no treino)
  → Normalização (pixels de 0..255 para -1..1)
  → MobileNetV2 (base convolucional, 2,26 milhões de parâmetros)
  → Global Average Pooling (7x7x1280 → 1280 valores)
  → Dense 128 neurônios, ReLU
  → Dropout 30%
  → Dense 5 neurônios, Softmax  → probabilidade de cada flor
```

**Treinamento em 2 fases**

| | Fase 1: extração de características | Fase 2: ajuste fino |
|---|---|---|
| O que treina | só as camadas novas (base congelada) | camadas novas + últimas 30 camadas da MobileNetV2 |
| Otimizador | Adam, taxa 0,001 | Adam, taxa 0,00001 |
| Épocas (máx.) | 10 | 6 |

- Função de perda: entropia cruzada categórica (`sparse_categorical_crossentropy`)
- Lote: 32 imagens · Parada antecipada (`EarlyStopping`) olhando a perda na validação
- Divisão estratificada: 70% treino, 15% validação, 15% teste (fotos nunca vistas)

Os números finais (acurácia, matriz de confusão, precisão/recall por classe) ficam em
`resultados/metricas.json` e `resultados/relatorio_classificacao.txt`.

## Limitações

- A rede sempre responde uma das 5 classes. Por isso o app mostra a confiança e avisa
  quando ela fica abaixo do limite configurado (padrão 60%).
- Fotos com várias flores, muito escuras ou de longe tendem a errar mais.
