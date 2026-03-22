# Lab 5 - Topicos em IA

Treino fim a fim do transformer com multi30k (1000 frases so pra nao explodir o pc). Dataset e tokenizer vem do huggingface. O modelo ta em pytorch porque no lab 4 a gente fez em numpy e pra Adam/backward precisa de grafo.

Instalar: `py -m pip install -r requirements.txt`  
Rodar: `py -m src.main`

Na primeira vez baixa o dataset e o bert multilingual. Se nao tiver net cai num fallback fake so pra nao quebrar.

Arquivos: `dataset_loader` (dados), `tokenization` (bert + start/end no alemao + pad), `model` (128 dim, 4 heads, 2 layers), `train` (loop, crossentropy ignora pad, adam), `inference` (greedy decode). Depois do treino geral eu rodo uns passos a mais so na primeira frase pra overfitting bater certo na tarefa 4.

Tag **v1.0** no commit que for entregar (pedido do prof).

Partes com IA (dataset/tokenizer): ok revisar. Loop de treino e modelo eu montei em cima do que estudamos no transformer. Gabriel Lages
