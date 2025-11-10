# 🔥 IronCode2 - Encoder Fine-tuning com LoRA

Script para fine-tuning do encoder CodeT5 usando LoRA (Low-Rank Adaptation) para detecção de vulnerabilidades em código PHP.

## 📋 Características

- ✅ **Fine-tuning eficiente com LoRA**: Treina apenas 0.3% dos parâmetros
- ✅ **Suporte a múltiplas vulnerabilidades**: XSS, SQL Injection, Command Injection, LFI, etc.
- ✅ **Configuração flexível via YAML**: Customize todos os hiperparâmetros
- ✅ **Métricas completas**: Accuracy, F1, Precision, Recall
- ✅ **Early stopping**: Evita overfitting
- ✅ **Mixed precision training**: bf16/fp16 para acelerar treinamento

## 🚀 Uso Rápido

### 1. Ativar ambiente virtual

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Executar treinamento

```powershell
python ml-engine/src/ironcode2_ml/training/train_encoder.py
```

### 3. Especificar configuração customizada

```powershell
python ml-engine/src/ironcode2_ml/training/train_encoder.py \
    --config ml-engine/configs/train.encoder.yaml \
    --output-dir ./adapters/encoder-v1
```

## ⚙️ Configuração

### train.encoder.yaml

```yaml
seed: 42
trainer:
  epochs: 3
  lr: 2e-5
  precision: bf16
  grad_accum_steps: 8
  micro_batch_size: 1
data:
  max_seq_len: 1536
  path: "data/dataset.jsonl"
model_cfg: "ml-engine/configs/models.yaml"
```

### models.yaml (Encoder)

```yaml
encoder:
  model_id: "Salesforce/codet5-base"
  num_labels: 3  # 0: safe, 1: vulnerable, 2: suspicious
  max_len: 1536
  lora:
    enabled: true
```

## 📊 Formato dos Dados

O dataset deve estar em formato JSONL (`data/dataset.jsonl`):

```jsonl
{"text": "<?php echo $_GET['user']; ?>", "label": 1}
{"text": "<?php echo htmlspecialchars($_GET['user']); ?>", "label": 0}
{"text": "<?php $sql = \"SELECT * FROM users WHERE id = \" . $_GET['id']; ?>", "label": 1}
```

**Labels:**
- `0`: Código seguro
- `1`: Vulnerável
- `2`: Suspeito (opcional)

## 🧪 Testar Configuração

```powershell
python test_encoder_training.py
```

## 📦 Estrutura de Saída

Após o treinamento, os adapters LoRA serão salvos em:

```
adapters/encoder/
├── adapter_config.json
├── adapter_model.bin
├── training_config.yaml
├── tokenizer_config.json
└── special_tokens_map.json
```

## 🔧 Hiperparâmetros Principais

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| `epochs` | 3 | Número de épocas de treinamento |
| `lr` | 2e-5 | Learning rate |
| `micro_batch_size` | 1 | Batch size por dispositivo |
| `grad_accum_steps` | 8 | Acumulação de gradiente (batch efetivo = 8) |
| `max_seq_len` | 1536 | Tamanho máximo da sequência |
| `precision` | bf16 | Precisão (bf16/fp16/fp32) |

## 📈 Métricas de Avaliação

O script calcula automaticamente:
- **Accuracy**: Precisão geral
- **F1-Score**: Média ponderada
- **Precision**: Precisão por classe
- **Recall**: Revocação por classe

## 🎯 LoRA Configuration

```python
LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,                    # Rank (dimensão interna)
    lora_alpha=32,          # Scaling factor
    lora_dropout=0.1,       # Dropout
    target_modules=["q", "v"],  # Módulos de atenção
    bias="none"
)
```

## 💡 Dicas de Performance

1. **GPU Memory**: Se encontrar erros de memória, reduza `micro_batch_size` ou `max_seq_len`
2. **Convergência lenta**: Aumente `lr` ou reduza `grad_accum_steps`
3. **Overfitting**: Ative early stopping ou aumente dropout
4. **Dataset pequeno**: Use data augmentation ou modelos menores

## 🐛 Troubleshooting

### Erro: CUDA out of memory
```yaml
trainer:
  micro_batch_size: 1
  grad_accum_steps: 16  # Aumentar para compensar batch menor
```

### Erro: Model não converge
```yaml
trainer:
  lr: 3e-5  # Aumentar learning rate
  warmup_ratio: 0.1
```

### Erro: Arquivo de dados não encontrado
O script criará automaticamente dados de exemplo para teste.

## 📚 Recursos Adicionais

- [PEFT Documentation](https://huggingface.co/docs/peft)
- [CodeT5 Paper](https://arxiv.org/abs/2109.00859)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)

## 🤝 Contribuindo

Para adicionar novos tipos de vulnerabilidades, edite:
1. `data/dataset.jsonl` - Adicione exemplos
2. `models.yaml` - Ajuste `num_labels` se necessário
3. Retreine o modelo

---

**Desenvolvido por**: IronCode2 Team 🚀
