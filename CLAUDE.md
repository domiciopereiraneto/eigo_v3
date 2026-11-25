# CLAUDE.md — eigo v3

Este repositório corre a campanha de experiências de um artigo para a IEEE TEC: algoritmos
evolutivos contra o AdamW na optimização, em tempo de inferência, dos prompt embeddings de modelos
de difusão. A campanha dura semanas e usa várias máquinas, por isso um erro custa caro.

## Lê primeiro

1. `GUIA_CAMPANHA_V3.md`: o procedimento, passo a passo (preparar máquinas, plano, lançar,
   acompanhar, juntar resultados, prolongar uma unidade). Segue-o.
2. `V3_CHANGES.md`: o protocolo decidido a 2026-11-25, o que mudou em relação ao `eigo_v2`, o que
   foi verificado e o que não foi.
3. `configs/campaign/drawbench_v3.yaml`: a especificação da campanha (72 unidades).

## Regras

- **Não alteres o código nem a especificação da campanha.** Se encontrares um erro, pára, mostra-o
  e propõe a correcção; só se aplica depois de confirmada com os orientadores (Penousal Machado e
  João Correia). Mudar um parâmetro muda a identidade das corridas, e o que já está feito deixa de
  ser reconhecido. A única alteração permitida a meio é aumentar um orçamento (`max_evaluations`),
  como descreve a secção 10 do guia.
- **Só GPUs NVIDIA RTX A6000, uma unidade por GPU e mais nada nessa GPU.** Os orçamentos seguem o
  custo teórico, mas os tempos reais também são reportados. Nunca uses `--any-gpu`.
- **Cada unidade corre numa só máquina.** Nunca lances a mesma unidade em dois sítios.
- **A campanha começou do zero.** Não copies nem aproveites resultados de `~/eigo_v2` ou
  `~/eigo_nm`, e não apagues nem alteres nada nessas pastas.
- Não apagues `checkpoint.pt`, nem nada dentro de `runs/`, sem perguntar.
- Não descarregues modelos nem copies caches grandes sem perguntar.
- Não lances nem pares workers sem o utilizador o pedir. Antes de lançar, mostra o plano (dias por
  GPU) e a saída do `--dry-run`.

## Várias máquinas

A campanha corre em várias máquinas com sistemas de ficheiros separados. Trabalha a partir da
máquina central (crai04) e chega às outras por `ssh` e `rsync`, como no guia: uma só sessão trata de
todas. Se o `ssh` pedir password, pára e pede ao utilizador que configure a chave (`ssh-copy-id`);
nunca peças nem escrevas passwords. Em cada máquina há um só worker, na sessão tmux `campaign_v3`,
lançado com `scripts/start_worker.sh`.

## Como se corre

- Python: `~/miniconda3/envs/eigo_v2/bin/python`, com `PYTHONPATH` na raiz do repositório. O
  ambiente tem o `eigo_v2` instalado em modo editável; sem o `PYTHONPATH` corres o código errado.
- Workers sempre em `tmux`, com o caminho completo do Python (o `conda activate` não passa para
  dentro do tmux). Os comandos exactos estão no guia.
- Testes em CPU, antes de qualquer alteração e depois dela (têm de passar os 140; não tocam nas
  GPUs): `CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD ~/miniconda3/envs/eigo_v2/bin/python -m pytest -q`
- Estado da campanha: `python scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml status`.
  O detalhe de cada unidade está em `runs/drawbench_campaign/logs/<unidade>.log`.

## Pára e pergunta

Quando uma unidade ficar `FAILED`; quando um teste de fumo falhar; quando uma GPU não for uma
A6000; quando o plano der dias muito diferentes entre GPUs; ou quando o que vês não bater com o
guia.

## Ponto da situação

Quando te pedirem, dá: unidades feitas, a correr e falhadas por máquina; tempo que falta; e quantas
corridas do AdamW pararam por gradiente não finito (`stop_reasons` nos `aggregate.json`).

## Commits

Ramo `v3`. Um commit por alteração, com a razão na mensagem. Não faças push sem o utilizador pedir.
