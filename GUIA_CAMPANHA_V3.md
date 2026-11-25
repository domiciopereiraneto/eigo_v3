# Guia da campanha v3: como correr em várias máquinas

Escrito a 2026-11-25. Quem corre a campanha é o Domício. Nada está a correr: este guia diz o que
está pronto e o que fazer, por ordem. O que mudou no código está em `V3_CHANGES.md`.

## 1. As regras

1. **Só GPUs iguais: NVIDIA RTX A6000 (48 GB).** Os orçamentos seguem o custo teórico, mas também
   reportamos tempos reais, e esses só se comparam em hardware igual. O `worker` recusa uma GPU de
   outro modelo (`gpu_name` na especificação). Não uses `--any-gpu` em corridas para o artigo.
2. **Uma unidade por GPU, e mais nada nessa GPU.** Duas corridas na mesma GPU estragam os tempos.
3. **O mesmo código e o mesmo ambiente em todas as máquinas**: este repositório no mesmo commit, e
   o ambiente `eigo_v2` (torch 2.8.0+cu128, optuna 5.1.0).
4. **Cada unidade corre numa só máquina.** Nunca lances a mesma unidade em dois sítios.
5. **Não alteres `configs/campaign/drawbench_v3.yaml` a meio.** Mudar um parâmetro muda a
   identidade das corridas, e o que já está feito deixa de ser reconhecido.

## 2. O que é a campanha

Uma *unidade* é `<modelo>__<optimizador>__<métrica>`. São 3 modelos × 8 optimizadores × 3 métricas =
72 unidades. Cada unidade faz a afinação no Optuna (30 trials × 10 prompts do DiffusionDB) e depois
os 200 prompts do DrawBench. Duas excepções:

- `snes_ext` não tem afinação: usa os parâmetros do `snes` do mesmo modelo e métrica.
- `snes_ext` só arranca quando o `snes` e o `adamw240` do mesmo modelo e métrica acabarem, porque o
  orçamento dele é calculado dos tempos medidos desses dois. **Por isso estas três unidades têm de
  ficar na mesma máquina.**

Duração de uma unidade numa A6000, medida a 2026-11-25 (afinação + 200 prompts):

| | 5 métodos sem gradiente (cada) | `adamw` | `adamw240` | `snes_ext` |
|---|---|---|---|---|
| SD 1.5 | 54 h | 85 h | cerca de 11 dias | cerca de 5,5 dias |
| SANA-Sprint | 11 h | 16 h | 31 h | 16 h |
| SDXL-Turbo | 6 h | 8 h | 16 h | 8 h |

No SD 1.5, `adamw240` seguido de `snes_ext` são 16 dias por métrica: é o caminho mais longo da
campanha. Começa por aí.

## 3. O que já está feito

Em `runs/drawbench_campaign/` está uma cópia do que a campanha v2 calculou no crai04 (a pasta
`eigo_v2/runs` não foi tocada). O v3 reconhece tudo e não repete nada:

| Unidade | Estado |
|---|---|
| `sd15__adamw__hpsv2` | completa |
| `sd15__adamw__clipscore` | falhou no prompt 132; 131 feitos; retoma do checkpoint |
| `sd15__adamw__imagereward` | falhou no prompt 187; 186 feitos; retoma do checkpoint |
| `sd15__ga__*` (3 métricas) | afinadas; 155, 56 e 71 prompts feitos |

O que a v2 calculou no crai03 (`cosyne`, `sep_cmaes`, `zero_order` no SD 1.5) está lá: copia essa
pasta para `eigo_v3/runs/drawbench_campaign/` no crai03 antes de lançar (passo 4).

Os testes de fumo em GPU passaram no SDXL-Turbo e no SANA-Sprint (os oito braços). Estão em
`runs/drawbench_campaign_smoke/` e podem ser apagados.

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
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml plan \
    --workers crai04:0,1,2 crai03:0,1,2 MAQ3:0,1,2 \
    --pin 'sd15__adamw__*=crai04' --pin 'sd15__ga__*=crai04' \
    --pin 'sd15__cosyne__*=crai03' --pin 'sd15__sep_cmaes__*=crai03' --pin 'sd15__zero_order__*=crai03' \
    -o configs/campaign/plan_v3.yaml
```

- `--workers MAQ:GPUS` lista as GPUs de cada máquina. O nome tem de ser o `hostname` da máquina.
- `--pin 'PADRÃO=MAQ'` prende a uma máquina as unidades que já lá têm resultados parciais. Os
  cinco `--pin` acima são os necessários hoje.
- O comando deixa de fora as unidades já completas, reparte as restantes pelo custo estimado, e
  mantém cada `snes_ext` na máquina do `snes` e do `adamw240` de que depende.
- No fim imprime a carga de cada GPU em dias. Com três máquinas de 3 GPUs dá cerca de 22 a 24 dias
  no crai04 (a cadeia do SD 1.5) e 7 dias nas outras.

Podes editar o `plan_v3.yaml` à mão, respeitando duas coisas: cada unidade aparece uma só vez, e
`snes`, `adamw240` e `snes_ext` do mesmo modelo e métrica ficam na mesma máquina.

Já existe um `configs/campaign/plan_v3.yaml` feito à mão para duas máquinas (crai04: a cadeia do
SD 1.5; crai03: a parte dela do SD 1.5 mais os dois modelos rápidos). Serve se forem só essas duas.

Depois copia o plano para todas as máquinas:

```bash
scp configs/campaign/plan_v3.yaml MAQ:eigo_v3/configs/campaign/
```

## 6. Lançar em cada máquina

```bash
cd ~/eigo_v3
PY=~/miniconda3/envs/eigo_v2/bin/python
export PYTHONPATH=$PWD
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml --retry-failed --dry-run
tmux new -d -s campaign_v3 "cd ~/eigo_v3 && PYTHONPATH=$PWD $PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml worker --plan configs/campaign/plan_v3.yaml --retry-failed 2>&1 | tee -a campaign_$(hostname -s).log"
```

- O primeiro comando (`--dry-run`) só mostra o que cada GPU vai fazer. Confere antes de lançar.
- Usa o caminho completo do Python e o `PYTHONPATH`: dentro do tmux o `conda activate` não vale, e
  o ambiente tem o `eigo_v2` instalado em modo editável.
- `--retry-failed` é o que retoma os dois lotes do AdamW que falharam.
- Se o `hostname` não for o nome que está no plano, acrescenta `--host NOME`.
- Para parar: `tmux send-keys -t campaign_v3 C-c`. As unidades em curso param e retomam do
  checkpoint quando voltares a lançar o mesmo comando.

## 7. A primeira coisa a verificar

No crai04, os dois lotes do AdamW retomam no prompt que tinha o gradiente não finito. Com o v3 esse
prompt tem de terminar sozinho e o lote seguir. Na primeira meia hora:

```bash
grep -h "stopping this prompt" runs/drawbench_campaign/logs/sd15__adamw__clipscore.log runs/drawbench_campaign/logs/sd15__adamw__imagereward.log
```

Tem de aparecer uma linha por lote. Se um lote voltar a sair com `FloatingPointError`, pára e
avisa: é a única parte do v3 que só foi testada com um objectivo de brincar.

## 8. Acompanhar

```bash
$PY scripts/campaign.py --spec configs/campaign/drawbench_v3.yaml status
```

Mostra, por unidade, o estado (`pending`, `tuned`, `running`, `done`, `FAILED`), os trials e os
prompts feitos. O detalhe de cada unidade está em `runs/drawbench_campaign/logs/<unidade>.log`.

- `FAILED`: lê o fim do log dessa unidade. Corrigida a causa, relança o worker com
  `--retry-failed`; retoma de onde ficou.
- `left for a later run`: uma `snes_ext` cujo `snes` ou `adamw240` não está nessa máquina nem a
  correr. Confere o plano.

## 9. Juntar os resultados

Na máquina central, para cada outra máquina (pode fazer-se com a campanha a correr):

```bash
rsync -a --exclude claims MAQ:eigo_v3/runs/drawbench_campaign/ ~/eigo_v3/runs/drawbench_campaign/
```

As unidades escrevem em pastas separadas, por isso juntam-se sem conflitos, desde que cada
unidade tenha corrido numa só máquina. Depois, `status` na central mostra a campanha inteira.

Para mudar uma unidade de máquina a meio: pára o worker da origem, copia para o destino as pastas
`tuning/<unidade>`, `drawbench/<unidade>`, `configs/<unidade>` e os ficheiros `state/<unidade>.*`,
muda a unidade de sítio no plano das duas máquinas, e relança.

## 10. Orçamentos teóricos e tempos reais

- **Os orçamentos seguem a teoria.** Um passo de AdamW conta como 3 avaliações com checkpointing
  (SD 1.5) e 2 sem ele (SDXL-Turbo, SANA-Sprint): 80 e 120 passos equivalem às 240 avaliações dos
  outros métodos. Cada `summary.json` regista o custo em NFE (`cost`).
- **Os tempos reais ficam registados** em cada corrida (`time`), com a máquina e o modelo da GPU
  (`machine`). O `report.md` de cada lote lista as máquinas e avisa se houver GPUs diferentes.
- O `snes_ext` é o único orçamento que sai de tempos medidos: gerações inteiras que cabem no tempo
  médio do `adamw240`. O valor e as contas ficam no cabeçalho de
  `runs/drawbench_campaign/configs/<unidade>/batch_tuned.yaml`. Como a corrida guarda o melhor em
  cada avaliação, o mesmo resultado lê-se também no ponto teórico (720 avaliações no SD 1.5, 480
  nos outros).
- No artigo, indica por unidade do AdamW quantas corridas pararam por gradiente não finito
  (`stop_reasons` no `aggregate.json`).

## 11. Comparar os braços

Com tudo junto na máquina central, `eigo compare` faz as comparações emparelhadas por prompt, a
um orçamento comum, com os testes estatísticos (ver o `README.md`).
