# Setup da conta AWS pessoal de teste

Caminho usado na conta de teste: usuário IAM com `aws login` (sem access keys e sem AWS
Organizations), uma role que simula o cientista e os recursos do projeto em `us-east-1`.
Quotas, preços e recursos são por região.

| Nome | O que é |
| --- | --- |
| `leandro-admin` | Usuário IAM admin e profile da AWS CLI usado para montar o ambiente |
| `iu-data-scientist` | Role com as permissões do cientista |
| `iu-ds` | Profile da AWS CLI que assume a `iu-data-scientist` a partir do `leandro-admin` |
| `iu-ai-engineer-tracking-<ACCOUNT_ID>` | Bucket de tracking (métricas, datasets, código e modelos) |
| `iu-ai-engineer-sagemaker-exec` | Execution role que o SageMaker assume para rodar os jobs |

## 1. Proteger a conta e controlar custo (console, como root)

1. **MFA no root:** canto superior direito → *Security credentials* → *Assign MFA device*.
   Não crie access keys para o root.
2. **Billing para usuários IAM:** *Account* → *IAM user and role access to Billing information* → *Activate*.
3. **Budget:** *Billing and Cost Management* → *Budgets* → *Monthly cost budget* (ex.: US$ 30,
   alertas em 50%, 80% e 100%).

## 2. Usuário IAM admin

*IAM* → *Users* → *Create user* → `leandro-admin` → marque *Provide user access to the AWS
Management Console* → senha → anexe `AdministratorAccess` → crie. Depois, em *Security
credentials* do usuário, registre o MFA. Daqui em diante, não use mais o root.

## 3. AWS CLI com `aws login` (sem access keys)

O `aws login` exige AWS CLI 2.32 ou mais recente e gera credenciais temporárias renovadas
automaticamente a partir do login do console.

```bash
brew install awscli               # ou brew upgrade awscli
aws --version                     # >= 2.32
```

A página que o `aws login` abre pode oferecer só o login de root. Para usar o usuário IAM:

1. No navegador, saia do root e entre como `leandro-admin` pela URL da conta:
   `https://<ACCOUNT_ID>.signin.aws.amazon.com/console`
2. No terminal:
   ```bash
   aws login --profile leandro-admin          # escolha a sessão do leandro-admin
   aws sts get-caller-identity --profile leandro-admin   # deve terminar em :user/leandro-admin
   ```

Se o `Arn` terminar em `:root`, refaça com `aws logout --profile leandro-admin` e repita.
Root não pode assumir roles, então o passo 5 falharia.

O pacote depende de `boto3[crt]` porque o boto3 só lê o `login_session` do `aws login` com o `awscrt`.

## 4. Política e role do cientista

*IAM* → *Policies* → *Create policy* → aba *JSON* → cole a política abaixo trocando
`<ACCOUNT_ID>` (12 dígitos, sem traços) → salve como `iu-ai-engineer-data-scientist`.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "SageMaker", "Effect": "Allow", "Action": "sagemaker:*", "Resource": "*"},
    {"Sid": "TrackingBucket", "Effect": "Allow",
     "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
     "Resource": ["arn:aws:s3:::iu-ai-engineer-tracking-<ACCOUNT_ID>",
                  "arn:aws:s3:::iu-ai-engineer-tracking-<ACCOUNT_ID>/*"]},
    {"Sid": "TrainingLogs", "Effect": "Allow",
     "Action": ["logs:GetLogEvents", "logs:FilterLogEvents", "logs:DescribeLogStreams"],
     "Resource": "*"},
    {"Sid": "ReadQuotas", "Effect": "Allow",
     "Action": ["servicequotas:GetServiceQuota", "servicequotas:ListServiceQuotas"],
     "Resource": "*"},
    {"Sid": "ReadPrices", "Effect": "Allow", "Action": "pricing:GetProducts", "Resource": "*"},
    {"Sid": "InstanceMetrics", "Effect": "Allow", "Action": "cloudwatch:GetMetricData",
     "Resource": "*"},
    {"Sid": "PassExecutionRole", "Effect": "Allow", "Action": "iam:PassRole",
     "Resource": "arn:aws:iam::<ACCOUNT_ID>:role/iu-ai-engineer-sagemaker-exec",
     "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}},
    {"Sid": "ReaperCheck", "Effect": "Allow",
     "Action": ["lambda:GetFunction", "events:DescribeRule"],
     "Resource": ["arn:aws:lambda:us-east-1:<ACCOUNT_ID>:function:iu-ai-engineer-endpoint-reaper",
                  "arn:aws:events:us-east-1:<ACCOUNT_ID>:rule/iu-ai-engineer-endpoint-reaper"]}
  ]
}
```

Para que serve cada permissão (o que quebra sem ela):

| Sid | Usado por | Sem a permissão |
| --- | --- | --- |
| `SageMaker` | `submit` (inclui achar o job de cache em andamento), `status`, `logs`, `models cache`, `warm-pool`, `studio`, `deploy`, `invoke` (`InvokeEndpoint` e a tag `iu:last-invoked` via `AddTags`), `teardown`, `endpoints list` | Nada roda |
| `TrackingBucket` | plano (dataset, cache de modelos), `size` (amostra do dataset), `status`, `metrics`, `studio`, envio de dataset local (`submit`, `datasets upload`) | Plano e acompanhamento falham |
| `TrainingLogs` | `logs` | Sem os logs do CloudWatch |
| `ReadQuotas` | `size` (marca instâncias sem quota) | O `size` mostra "Quotas não consultadas" |
| `ReadPrices` | plano, `size`, `status` (custo) | Custo pela tabela de fallback ou "n/d" |
| `InstanceMetrics` | `studio` (CPU, memória, GPU e disco da instância, do CloudWatch) | O card "Uso da instância" mostra "sem permissão" com o que falta; o resto do studio segue normal |
| `PassExecutionRole` | `submit`, `models cache`, `deploy` (o model e o endpoint config usam a execution role) | O job ou o endpoint não é criado |
| `ReaperCheck` | `deploy`, `reaper status` (confere se o reaper existe, só leitura) | O `deploy` acha que o reaper não está instalado e bloqueia |

O `size` e o plano também leem o `config.json` e o tokenizer do modelo no Hugging Face Hub (rede do
laptop, sem permissão da AWS) quando o modelo ainda não está no cache.

Situação no fim da F3 (05/12/2026, validada): a F2 não acrescentou permissões além de `ReadQuotas` (usada
pelo `size`). A F3 acrescenta `InstanceMetrics` (`cloudwatch:GetMetricData`), para o studio mostrar
o uso da instância; sem ela, o resto do studio funciona. O cache miss sem travar o agente, o
dataset local (`submit` e `datasets upload`) e o link direto do studio usam permissões que já
existiam (`sagemaker:*` e o bucket de tracking). O `docs search` lê o corpus que vai dentro do pacote e as evals das skills rodam com
um CLI simulado: nenhum dos dois chama a AWS.

Situação na F4 (05/12/2026, implementada; validação real pendente): entra `ReaperCheck`
(`lambda:GetFunction` e `events:DescribeRule`, só leitura, restritos ao reaper), para o `deploy`
conferir se o reaper existe.

Por que o `ReaperCheck` existe: o `deploy` se recusa a criar um endpoint sem o reaper instalado,
porque sem ele um endpoint esquecido cobraria GPU sem parar. Para saber se o reaper existe, o CLI
lê a Lambda (`lambda:GetFunction`: existe e o código é o mesmo do pacote, pelo `CodeSha256`) e a
regra do EventBridge (`events:DescribeRule`: existe e está `ENABLED`; sem o agendamento a Lambda
nunca roda). Sem as duas, a leitura dá acesso negado, o CLI trata como "reaper não instalado" e o
`deploy` bloqueia com `reaper_missing`. São só de leitura e restritas aos dois ARNs: o cientista
não altera, não desliga e não dispara o reaper. (O `GetFunction` também devolve um link para o
código e as tags; dá para reduzir para `lambda:GetFunctionConfiguration` se a versão exibida não
fizer falta.)

**Isso é a solução da conta de teste.** Na conta da empresa, o endpoint e o reaper devem ser
criados de outro jeito (governança, IaC, sem Lambda/IAM criados pelo CLI); o que precisa ser
levantado está em `TODO.md` → "F4 · Endpoint e reaper na conta da empresa".

Deploy, invoke, teardown e `endpoints list` usam `sagemaker:*` e o
`iam:PassRole` que já existiam. A instalação do reaper (`reaper install`) é feita pelo admin
(seção 9). A execution role precisa ler o modelo base em `models/` e o `model.tar.gz` em
`sagemaker/` (o inline `tracking-bucket` já cobre) e baixar a imagem LMI do ECR (coberto pela
`AmazonSageMakerFullAccess`).

*IAM* → *Roles* → *Create role* → *AWS account* → *This account* → anexe
`iu-ai-engineer-data-scientist` → nome `iu-data-scientist`.

Profile `iu-ds`:

```bash
aws configure set role_arn arn:aws:iam::<ACCOUNT_ID>:role/iu-data-scientist --profile iu-ds
aws configure set source_profile leandro-admin --profile iu-ds
aws configure set region us-east-1 --profile iu-ds
AWS_PROFILE=iu-ds aws sts get-caller-identity       # assumed-role/iu-data-scientist/...
AWS_PROFILE=iu-ds uv run iu-ai-engineer doctor      # na raiz do repo
```

Plano B, se alguma ferramenta não entender o profile:
`eval "$(aws configure export-credentials --profile iu-ds --format env)"` (e depois
`unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN`).

## 5. Quotas de GPU

Confira antes de pedir aumento: a conta de teste já veio com quota para g4dn, g5 e g6.

```bash
export AWS_PAGER=""
aws service-quotas list-service-quotas --service-code sagemaker \
  --region us-east-1 --profile leandro-admin \
  --query "Quotas[?(contains(QuotaName,'ml.g4dn.') || contains(QuotaName,'ml.g5.') || contains(QuotaName,'ml.g6.')) && (contains(QuotaName,'.xlarge for') || contains(QuotaName,'.2xlarge for')) && (contains(QuotaName,'training job usage') || contains(QuotaName,'endpoint usage'))].[QuotaName,Value] | sort_by(@, &[0])" \
  --output table
```

**Atenção em conta nova:** o valor que o Service Quotas mostra pode não ser o limite que o
SageMaker aplica. Na conta de teste, a tabela mostrava `ml.m5.xlarge for training job usage` = 15,
mas o `CreateTrainingJob` recusou com `ResourceLimitExceeded ... is 0 Instances`. O teste real é
submeter um job (uma recusa não custa nada). Se o limite efetivo for 0 e o Service Quotas já
mostrar um valor maior, abra um caso em *AWS Support → Create case → Service limit increase →
SageMaker*, informando região, instâncias e o erro.

Instância padrão dos testes: **ml.g6.xlarge** (L4, ~22 GiB, suporta bf16). Mais barata:
**ml.g4dn.xlarge** (T4, 16 GiB, sem bf16). Se alguma quota estiver em 0, peça aumento:

```bash
aws service-quotas list-aws-default-service-quotas --service-code sagemaker --region us-east-1 \
  --profile leandro-admin --query "Quotas[?QuotaName=='ml.g6.xlarge for training job usage'].QuotaCode" --output text
aws service-quotas request-service-quota-increase --service-code sagemaker --region us-east-1 \
  --profile leandro-admin --quota-code <QUOTA_CODE> --desired-value 1
```

## 6. Bucket de tracking

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --profile leandro-admin --query Account --output text)
aws s3 mb "s3://iu-ai-engineer-tracking-${ACCOUNT_ID}" --region us-east-1 --profile leandro-admin
AWS_PROFILE=iu-ds aws s3 ls "s3://iu-ai-engineer-tracking-${ACCOUNT_ID}"   # não pode dar AccessDenied
```

Se der `AccessDenied` no `iu-ds`, confira se a política está anexada à role e se os ARNs do
bucket na política estão com o `<ACCOUNT_ID>` certo.

## 7. Execution role

```bash
cat > /tmp/trust.json <<'EOF'
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
  "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
EOF
aws iam create-role --role-name iu-ai-engineer-sagemaker-exec \
  --assume-role-policy-document file:///tmp/trust.json --profile leandro-admin
# Só para teste. TODO: trocar por política mínima (S3 do bucket, logs, ECR das DLCs).
aws iam attach-role-policy --role-name iu-ai-engineer-sagemaker-exec \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess --profile leandro-admin

cat > /tmp/s3.json <<EOF
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
  "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
  "Resource": ["arn:aws:s3:::iu-ai-engineer-tracking-${ACCOUNT_ID}",
               "arn:aws:s3:::iu-ai-engineer-tracking-${ACCOUNT_ID}/*"]}]}
EOF
aws iam put-role-policy --role-name iu-ai-engineer-sagemaker-exec \
  --policy-name tracking-bucket --policy-document file:///tmp/s3.json --profile leandro-admin
```

Conferir se o `iu-ds` pode entregar a role ao SageMaker (resultado esperado: `["allowed"]`):

```bash
aws iam simulate-principal-policy --profile leandro-admin \
  --policy-source-arn arn:aws:iam::${ACCOUNT_ID}:role/iu-data-scientist \
  --action-names iam:PassRole \
  --resource-arns arn:aws:iam::${ACCOUNT_ID}:role/iu-ai-engineer-sagemaker-exec \
  --context-entries ContextKeyName=iam:PassedToService,ContextKeyValues=sagemaker.amazonaws.com,ContextKeyType=string \
  --query "EvaluationResults[].EvalDecision"
```

## 8. Primeiro job

Ver `spikes/f0_lora_tracking/README.md`.

## 9. Reaper dos endpoints de teste (F4, admin)

Uma vez por conta e região, com o profile admin. Cria a IAM role, a Lambda e a regra do
EventBridge `iu-ai-engineer-endpoint-reaper` (a cada 10 min). A role da Lambda só lista e apaga
recursos do SageMaker com nome `iu-*`.

```bash
uv run iu-ai-engineer reaper install --profile leandro-admin             # mostra o que será criado
uv run iu-ai-engineer reaper install --yes --profile leandro-admin
AWS_PROFILE=iu-ds uv run iu-ai-engineer reaper status                   # instalado, rate(10 minutes)
AWS_PROFILE=iu-ds uv run iu-ai-engineer reaper run --dry-run --profile leandro-admin   # o que apagaria agora
```

Quota de endpoint: confira `ml.g6.xlarge for endpoint usage` (seção 5); o `deploy` usa a mesma
família da instância de treino por padrão (a mais barata em que o modelo cabe).

## Alternativa: IAM Identity Center

Para reproduzir o login da empresa (permission sets), é preciso ativar o IAM Identity Center
**com AWS Organizations**: a account instance não suporta permission sets nem acesso a contas.
Só com ele dá para testar se o SageMaker consegue assumir uma role `AWSReservedSSO_*` como
execution role. Na conta de teste seguimos sem Organizations, então esse teste fica para a
conta da empresa (ver `TODO.md`).

## Checklist

- [x] MFA no root e budget
- [x] `leandro-admin` com `aws login` e profile `iu-ds` funcionando (`doctor` ok)
- [x] Quotas de GPU conferidas (g4dn, g5 e g6 liberadas)
- [x] Bucket de tracking acessível pelo `iu-ds`
- [x] Execution role criada e `iam:PassRole` permitido
- [ ] Spike F0 rodado
- [ ] Reaper instalado (`reaper install --yes`) e `reaper status` ok no `iu-ds`
- [ ] Quota de endpoint para ml.g6.xlarge conferida
- [ ] Teste da role `AWSReservedSSO_*` (conta da empresa)
