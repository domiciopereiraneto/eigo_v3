# Guia da campanha v3: como correr em várias máquinas

Escrito a 2026-11-25. Quem corre a campanha é o Domício. Nada está a correr: este guia diz o que
está pronto e o que fazer, por ordem. O que mudou no código está em `V3_CHANGES.md`.

**A campanha começa do zero.** Os resultados da campanha v2 não são aproveitados (decisão de
2026-11-25): tudo é corrido com este código, e cada corrida regista a máquina e a GPU.

## 1. As regras

1. **Só GPUs iguais: NVIDIA RTX A6000 (48 GB).** Os orçamentos seguem o custo teórico, mas também
   reportamos tempos reais, e esses só se comparam em hardware igual. O `worker` recusa uma GPU de
   outro modelo (`gpu_name` na especificação). Não uses `--any-gpu` em corridas para o artigo.
2. **Uma unidade por GPU, e mais nada nessa GPU.** Duas corridas na mesma GPU estragam os tempos.
3. **O mesmo código e o mesmo ambiente em todas as máquinas**: este repositório no mesmo commit, e
   o ambiente `eigo_v2` (torch 2.8.0+cu128, optuna 5.1.0).
4. **Cada unidade corre numa só máquina.** Nunca lances a mesma unidade em dois sítios.
5. **Não alteres `configs/campaign/drawbench_v3.yaml` a meio.** Mudar um parâmetro muda a
   identidade das corridas, e o que já está feito deixa de ser reconhecido. A única excepção é
   aumentar um orçamento (`max_evaluations`), que retoma as corridas (secção 10).
6. **Não apagues os `checkpoint.pt` dos lotes.** São eles que permitem retomar e prolongar.

## 2. O que é a campanha

Uma *unidade* é `<modelo>__<optimizador>__<métrica>`. São 3 modelos × 8 optimizadores × 3 métricas =
72 unidades. Cada unidade faz a afinação no Optuna (30 trials × 10 prompts do DiffusionDB) e depois
os 200 prompts do DrawBench.

| Braço | Orçamento por prompt | Afinação |
|---|---|---|
| `sep_cmaes`, `snes`, `cosyne`, `ga`, `zero_order` | 240 avaliações (241 no zero-order) | própria |
| `adamw` | SD 1.5: 80 passos com checkpointing. SDXL-Turbo e SANA-Sprint: 120 passos sem checkpointing | própria, a esse orçamento |
| `adamw240` | 240 passos | própria, a 240 passos |
| `snes_ext` | SD 1.5: 90 gerações (1440 avaliações). SDXL-Turbo: 45 (720). SANA-Sprint: 55 (880) | nenhuma: usa os parâmetros do `snes` |

A única dependência entre unidades: **o `snes_ext` precisa do `snes` do mesmo modelo e métrica já
afinado, na mesma máquina.** O comando `plan` trata disso.

Duração de uma unidade numa A6000 (afinação + 200 prompts), pelos tempos medidos a 2026-11-25:

| | 5 métodos sem gradiente (cada) | `adamw` | `adamw240` | `snes_ext` |
|---|---|---|---|---|
| SD 1.5 | 54 h | 85 h | cerca de 11 dias | cerca de 7 dias |
| SANA-Sprint | 11 h | 16 h | 31 h | 18 h |
| SDXL-Turbo | 6 h | 8 h | 16 h | 9 h |

No total são cerca de 120 dias de GPU. A unidade mais longa é o `adamw240` do SD 1.5 (11 dias), por
isso a campanha nunca acaba em menos do que isso.

| Máquinas (3 GPUs cada) | Duração da campanha |
|---|---|
| 1 | cerca de 40 dias |
| 2 | cerca de 20 dias |
| 3 | cerca de 13 dias |
| 4 | cerca de 11 dias |

## 3. O que já foi verificado

- Testes em CPU: 140 passam (`python -m pytest -q`).
- Testes de fumo em GPU no crai04: os oito braços no SDXL-Turbo e no SANA-Sprint, sem falhas.
- A correcção do gradiente não finito foi testada no caso real: os dois lotes do AdamW que tinham
  falhado na v2 (CLIPScore no prompt 132, ImageReward no prompt 187) foram retomados numa cópia; o
  prompt problemático terminou com `non_finite_gradient` e o lote seguiu.

Pastas de teste que podem ser apagadas: `runs/drawbench_campaign_smoke/` (1,1 GB) e
`runs/drawbench_campaign_v2copy/` (14 GB, a cópia dos resultados da v2 usada no teste). A pasta
`eigo_v2/runs` não foi tocada.

## 4. Preparar cada máquina (uma vez)

Na máquina central (crai04), para cada máquina `MAQ`:

```bash
rsync -a --exclude runs --exclude __pycache__ ~/eigo_v3/ MAQ:eigo_v3/
```

Em cada máquina:

1. Ter o ambiente `eigo_v2` com as mesmas versões.
2. Ter os modelos na cache: `~/.cache/huggingface` (55 GB) e `~/.cache/ImageReward`. O mais simples
   é copiar essas duas pastas do crai04.
3. Confirmar as GPUs: `nvidia-smi --query-gpu=index,name,memory.total --format=csv`.
4. Correr o teste de fumo numa GPU livre (cerca de 30 minutos):

```bash
cd ~/eigo_v3 && PY=~/miniconda3/envs/eigo_v2/bin/python && PYTHONPATH=$PWD $PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml --smoke --only 'sdxl_turbo__*__clipscore' worker --gpus 0
```

   Tem de acabar com as 8 unidades `done` e sem nenhuma `FAILED`. Se a máquina vai correr o
   SANA-Sprint, repete com `'sana_sprint__adamw240__clipscore'`: o AdamW sem checkpointing chega a
   41,6 GB dos 48 GB.

## 5. Distribuir a carga: fazer o plano

O plano diz que unidades correm em que GPU de que máquina. Faz-se uma vez, na máquina central:

```bash
cd ~/eigo_v3 && PY=~/miniconda3/envs/eigo_v2/bin/python && export PYTHONPATH=$PWD
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml plan --workers crai04:0,1,2 crai03:0,1,2 MAQ3:0,1,2 -o configs/campaign/plan_v3.yaml
```

- `--workers MAQ:GPUS` lista as GPUs de cada máquina. O nome tem de ser o `hostname` da máquina.
- O comando reparte as unidades pelo custo medido, de forma a todas as GPUs acabarem ao mesmo
  tempo, e mantém cada `snes_ext` na máquina do `snes` de que depende.
- No fim imprime os dias de cada GPU. Confere que são parecidos.
- Se o voltares a correr mais tarde, deixa de fora as unidades já completas nessa máquina. Para
  manter numa máquina uma unidade que já lá tem resultados parciais: `--pin 'PADRÃO=MAQ'`.

Podes editar o `plan_v3.yaml` à mão, respeitando duas coisas: cada unidade aparece uma só vez, e
o `snes_ext` fica na máquina do `snes` do mesmo modelo e métrica.

O `configs/campaign/plan_v3.yaml` que está na pasta é o plano para duas máquinas (crai04 e crai03,
3 GPUs cada). Com outras máquinas, gera um novo.

Depois copia o plano para todas as máquinas:

```bash
scp configs/campaign/plan_v3.yaml MAQ:eigo_v3/configs/campaign/
```

## 6. Lançar em cada máquina

```bash
cd ~/eigo_v3
PY=~/miniconda3/envs/eigo_v2/bin/python
export PYTHONPATH=$PWD
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml --dry-run
tmux new -d -s campaign_v3 "cd ~/eigo_v3 && PYTHONPATH=$PWD $PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml 2>&1 | tee -a campaign_$(hostname -s).log"
```

- O primeiro comando (`--dry-run`) só mostra o que cada GPU vai fazer. Confere antes de lançar.
- Usa o caminho completo do Python e o `PYTHONPATH`: dentro do tmux o `conda activate` não vale, e
  o ambiente tem o `eigo_v2` instalado em modo editável.
- Se o `hostname` não for o nome que está no plano, acrescenta `--host NOME`.
- Para parar: `tmux send-keys -t campaign_v3 C-c`. As unidades em curso param e retomam do
  checkpoint quando voltares a lançar o mesmo comando.

## 7. Acompanhar

```bash
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml status
```

Mostra, por unidade, o estado (`pending`, `tuned`, `running`, `done`, `FAILED`), os trials e os
prompts feitos. O detalhe de cada unidade está em `runs/drawbench_campaign/logs/<unidade>.log`.

- `FAILED`: lê o fim do log dessa unidade. Corrigida a causa, relança o worker com
  `--retry-failed`; retoma de onde ficou.
- `deferred` ou `left for a later run`: um `snes_ext` cujo `snes` ainda não está afinado nessa
  máquina. Se o `snes` estiver a correr, o worker espera por ele sozinho. Se não estiver nessa
  máquina, o plano está errado.
- **Gradiente não finito no AdamW.** Já não mata o lote: esse prompt termina com o melhor que
  encontrou e o lote segue. Na v2, no SD 1.5, aconteceu uma vez nos primeiros 132 prompts do lote de
  CLIPScore, uma vez nos primeiros 187 do de ImageReward e nenhuma nos 200 do de HPSv2. Para ver
  quantos:

```bash
grep -c "stopping this prompt" runs/drawbench_campaign/logs/*adamw*.log
```

## 8. Juntar os resultados

Na máquina central, para cada outra máquina (pode fazer-se com a campanha a correr):

```bash
rsync -a --exclude claims MAQ:eigo_v3/runs/drawbench_campaign/ ~/eigo_v3/runs/drawbench_campaign/
```

As unidades escrevem em pastas separadas, por isso juntam-se sem conflitos, desde que cada
unidade tenha corrido numa só máquina. Depois, `status` na central mostra a campanha inteira.

Para mudar uma unidade de máquina a meio: pára o worker da origem, copia para o destino as pastas
`tuning/<unidade>`, `drawbench/<unidade>`, `configs/<unidade>` e os ficheiros `state/<unidade>.*`,
muda a unidade de sítio no plano das duas máquinas, e relança.

## 9. Orçamentos teóricos e tempos reais

- **Os orçamentos seguem a teoria.** Um passo de AdamW conta como 3 avaliações com checkpointing
  (SD 1.5) e 2 sem ele (SDXL-Turbo, SANA-Sprint): 80 e 120 passos equivalem às 240 avaliações dos
  outros métodos. Cada `summary.json` regista o custo em NFE (`cost`).
- **Os tempos reais ficam registados** em cada corrida (`time`), com a máquina e o modelo da GPU
  (`machine`). O `report.md` de cada lote lista as máquinas e avisa se houver GPUs diferentes.
- **O `snes_ext` serve as duas comparações com o `adamw240`**, lidas da mesma corrida, porque cada
  avaliação guarda o melhor até aí (`evaluations.csv`) e cada geração o tempo decorrido
  (`history.csv`):
  - ponto teórico: 720 avaliações no SD 1.5 (240 passos × 3) e 480 nos outros (240 × 2);
  - ponto de tempo igual: as gerações feitas no tempo que o `adamw240` demorou no mesmo prompt.
- No artigo, indica por unidade do AdamW quantas corridas pararam por gradiente não finito
  (`stop_reasons` no `aggregate.json`).

## 10. Prolongar uma unidade (mais gerações ou mais passos)

Os lotes guardam um `checkpoint.pt` por prompt, por isso prolongar não repete nada. Por exemplo,
se o `snes_ext` do SD 1.5 não chegar ao tempo do `adamw240`:

1. Na especificação, aumenta o `max_evaluations` desse braço (múltiplo de 16 no SNES).
2. Apaga o marcador da unidade: `rm runs/drawbench_campaign/state/<unidade>.batch.done`
3. Relança o worker nessa máquina. Cada prompt retoma do seu checkpoint e só corre o que falta.

Isto vale para o orçamento do lote. Mudar qualquer outro parâmetro obriga a repetir a unidade.

## 11. Comparar os braços

Com tudo junto na máquina central, `eigo compare` faz as comparações emparelhadas por prompt, a
um orçamento comum, com os testes estatísticos (ver o `README.md`).
