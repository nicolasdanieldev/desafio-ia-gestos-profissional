# Checklist de treinamento

Use este checklist para treinar ou melhorar o modelo no Teachable Machine.

## Classes

- [ ] `Curtir`
- [ ] `Pare`
- [ ] `Tchau`
- [ ] `Neutro`

## Captura de imagens

- [ ] Capturar pelo menos 40 imagens por classe.
- [ ] Variar a distancia da mao em relacao a camera.
- [ ] Variar o angulo da mao.
- [ ] Variar a iluminacao.
- [ ] Usar fundos diferentes.
- [ ] Capturar gestos com mao direita e esquerda, se possivel.
- [ ] Incluir exemplos negativos na classe `Neutro`.

## Testes apos o treino

- [ ] Testar com luz normal.
- [ ] Testar com pouca luz.
- [ ] Testar com fundo diferente.
- [ ] Testar com a mao mais distante.
- [ ] Testar com outra pessoa.
- [ ] Testar movimento rapido.
- [ ] Testar duas maos na camera.

## Sinais de que o modelo precisa melhorar

- A confianca fica baixa mesmo com o gesto correto.
- O modelo confunde `Pare` com `Tchau`.
- O modelo reconhece um gesto quando nao ha mao na tela.
- O resultado oscila muito entre classes.

## Exportacao

Depois de treinar:

1. Clique em `Export Model`.
2. Escolha `TensorFlow`.
3. Clique em `Download my model`.
4. Extraia o arquivo zip.
5. Coloque `keras_Model.h5` e `labels.txt` na pasta do projeto.
