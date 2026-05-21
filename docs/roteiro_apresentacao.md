# Roteiro de apresentacao

## 1. Introducao

Neste projeto, eu desenvolvi uma IA capaz de reconhecer gestos da mao em tempo real usando a webcam. A ideia veio de um desafio hands-on da FIAP, na Semana Carreira Tech 2026, com foco em mostrar como uma IA aprende a partir de exemplos.

## 2. Como foi feito

Primeiro, criei as classes no Teachable Machine: `Curtir`, `Pare`, `Tchau` e `Neutro`. Depois, coletei imagens pela webcam variando posicao, distancia, iluminacao e angulo da mao. Em seguida, treinei o modelo e exportei os arquivos `keras_Model.h5` e `labels.txt`.

## 3. Parte tecnica

No Python, usei TensorFlow/Keras para carregar o modelo treinado e OpenCV para capturar a webcam. Cada frame passa por preprocessamento: conversao para RGB, redimensionamento para `224x224` e normalizacao dos pixels. Depois disso, o modelo retorna a probabilidade de cada classe.

## 4. Melhoria aplicada

Uma melhoria importante foi aplicar suavizacao nas predicoes. Em vez de confiar em apenas um frame, o sistema calcula a media das ultimas predicoes. Isso reduz oscilacoes e deixa o reconhecimento mais estavel.

## 5. Conclusao

A principal aprendizagem e que a qualidade dos dados influencia diretamente o resultado da IA. Imagens mais variadas ajudam o modelo a reconhecer melhor os gestos em situacoes diferentes, conectando conceitos de inteligencia artificial, visao computacional e desenvolvimento de software.
