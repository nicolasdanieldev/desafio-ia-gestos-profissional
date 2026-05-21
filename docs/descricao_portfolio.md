# Descricao para portfolio

## IA de Reconhecimento de Gestos com a Mao

Desenvolvi uma aplicacao de visao computacional capaz de reconhecer gestos da mao em tempo real usando webcam, modelo treinado no Teachable Machine, TensorFlow/Keras e OpenCV.

O projeto reconhece gestos como `Curtir`, `Pare`, `Tchau` e `Neutro`. Cada frame da webcam passa por preprocessamento de imagem, normalizacao e predicao pelo modelo neural exportado. Para melhorar a estabilidade, a aplicacao aplica suavizacao temporal nas ultimas predicoes e usa um limite minimo de confianca.

## Tecnologias

- Python 3.11
- TensorFlow/Keras
- OpenCV
- NumPy
- Pillow
- Teachable Machine

## Funcionalidades

- Reconhecimento de gestos em tempo real.
- Captura de video pela webcam.
- Interface visual com gesto reconhecido e confianca.
- Painel com probabilidades por classe.
- Suavizacao das predicoes.
- Logs em CSV.
- Captura de prints da camera.
- Estrutura organizada para GitHub e portfolio.

## Aprendizados

O projeto demonstrou como a qualidade e a variedade dos dados impactam diretamente o desempenho de modelos de IA. Tambem reforcou fundamentos de visao computacional, ciencia de dados e desenvolvimento de software aplicado a interacoes em tempo real.
