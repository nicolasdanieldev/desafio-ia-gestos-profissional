<p align="center">
  <a href="https://www.fiap.com.br/">
    <img src="https://www.fiap.com.br/wp-content/themes/fiap2016/images/sharing/fiap.png" alt="FIAP" width="260">
  </a>
</p>

# IA de Reconhecimento de Gestos com a Mao

Projeto desenvolvido para o desafio hands-on da **FIAP - Semana Carreira Tech 2026, Live 02**: **Crie uma IA em 5 min que reconhece gestos com a mao**.

![Banner do projeto](docs/assets/hero-readme.svg)

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-Webcam-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
  <img alt="FIAP" src="https://img.shields.io/badge/FIAP-Hands--on-ED145B?style=for-the-badge">
</p>

## Sobre o desafio

A proposta do material da FIAP foi criar uma inteligencia artificial visual simples, funcional e treinada pelo proprio participante. O modelo aprende a reconhecer gestos feitos com a mao pela webcam, como:

| Classe | Gesto |
|---|---|
| `Curtir` | gesto positivo |
| `Pare` | mao aberta |
| `Tchau` | aceno |
| `Neutro` | ausencia de gesto valido |

O objetivo central nao foi programar uma IA do zero, mas entender na pratica como um modelo aprende a partir de exemplos. Nesta versao, o projeto foi levado para um formato mais profissional, rodando localmente em Python com interface visual, suavizacao das predicoes e registro dos resultados.

## Demonstracao visual

![Captura real do app reconhecendo gestos](docs/assets/demo-real.png)

Captura real do projeto em execucao, com a webcam aberta, o gesto reconhecido, a confianca do modelo e o painel de probabilidades.

![Interface conceitual do app](docs/assets/demo-hud.svg)

O aplicativo abre a webcam, prepara cada frame no tamanho esperado pelo modelo, executa a predicao e mostra na tela a classe mais provavel com a confianca calculada.

## Fluxo da solucao

![Pipeline do projeto](docs/assets/pipeline.svg)

1. Coleta das imagens no Teachable Machine.
2. Organizacao das classes `Curtir`, `Pare`, `Tchau` e `Neutro`.
3. Treinamento do modelo de imagem.
4. Exportacao em TensorFlow.
5. Execucao local com Python, TensorFlow/Keras e OpenCV.
6. Predicao em tempo real pela webcam.

## Resultado

O projeto reconhece gestos em tempo real e exibe:

| Recurso | Status |
|---|---|
| Captura pela webcam | Implementado |
| Modelo exportado do Teachable Machine | Implementado |
| Predicao em tempo real | Implementado |
| Suavizacao por media movel | Implementado |
| Limite minimo de confianca | Implementado |
| Interface visual na camera | Implementado |
| Logs em CSV | Implementado |
| Captura de prints pela tecla `S` | Implementado |

## Imagens FIAP

<p align="center">
  <a href="https://www.fiap.com.br/institucional/">
    <img src="https://www.fiap.com.br/wp-content/themes/fiap2016/images/fiap/vitrines/graduacao/lets-rock-the-future.png" alt="FIAP - Let's rock the future" width="720">
  </a>
</p>

<p align="center">
  <img src="https://www.fiap.com.br/imgs/institucional/photos-gallery/large/01.png" alt="FIAP campus" width="360">
  <img src="https://www.fiap.com.br/imgs/institucional/photos-gallery/large/06.png" alt="FIAP ambiente hands-on" width="360">
</p>

As imagens acima usam URLs publicas do site oficial da FIAP apenas para contextualizar o desafio academico.

## Tecnologias

| Tecnologia | Uso no projeto |
|---|---|
| Python 3.11 | execucao principal |
| TensorFlow/Keras | carregamento do modelo `.h5` |
| OpenCV | webcam, HUD e exibicao em tempo real |
| Pillow | preprocessamento da imagem |
| NumPy | arrays e calculo das probabilidades |
| Teachable Machine | treinamento visual do modelo |

## Como rodar

No Windows PowerShell, dentro da pasta do projeto:

```powershell
python app.py
```

Se for configurar do zero em outro computador:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Se o Windows apresentar erro de caminho longo ao instalar TensorFlow, crie o ambiente virtual em uma pasta curta, por exemplo `C:\venvs\gestos-tf215`.

## Arquivos obrigatorios

O Teachable Machine exporta dois arquivos importantes:

```txt
keras_Model.h5
labels.txt
```

Eles devem ficar na mesma pasta do `app.py`.

## Controles

| Tecla | Acao |
|---|---|
| `Q` | fecha o programa |
| `S` | salva um print da camera em `capturas/` |
| `R` | limpa o historico de suavizacao |

## Estrutura

```txt
desafio-ia-gestos-profissional/
|-- app.py
|-- predict_image.py
|-- keras_Model.h5
|-- labels.txt
|-- labels_example.txt
|-- requirements.txt
|-- .gitignore
|-- capturas/
|-- resultados/
|-- docs/
|   |-- assets/
|   |   |-- demo-real.png
|   |   |-- demo-hud.svg
|   |   |-- hero-readme.svg
|   |   |-- pipeline.svg
|   |-- checklist_treinamento.md
|   |-- descricao_portfolio.md
|   |-- roteiro_apresentacao.md
|   |-- texto_linkedin.md
|-- README.md
```

## O que foi aprendido

Este desafio mostra que a qualidade dos dados e mais importante do que parece. Um modelo treinado com poucas imagens ou imagens muito parecidas pode funcionar no primeiro teste, mas falhar com outra iluminacao, outro fundo, outra pessoa ou outro angulo da mao.

Na pratica, o projeto conecta conceitos de:

| Area | Aprendizado |
|---|---|
| Inteligencia Artificial | modelos aprendem padroes a partir de exemplos |
| Ciencia de Dados | dados variados melhoram a generalizacao |
| Desenvolvimento de Software | uma IA treinada pode virar aplicacao local |
| Visao Computacional | imagens da webcam viram entrada para predicao |

## Possiveis evolucoes

| Evolucao | Ideia |
|---|---|
| Controle por gestos | avancar slides ou controlar atalhos |
| Dashboard | visualizar confianca e historico das predicoes |
| MediaPipe | detectar mao antes de classificar o gesto |
| TensorFlow.js | levar a demo para o navegador |
| Dataset versionado | organizar imagens de treino por classe |

## Referencias

- [FIAP - site oficial](https://www.fiap.com.br/)
- [FIAP - pagina institucional](https://www.fiap.com.br/institucional/)
- [Teachable Machine](https://teachablemachine.withgoogle.com/)
- Material local do desafio: `hands-on-live-02.pdf`
