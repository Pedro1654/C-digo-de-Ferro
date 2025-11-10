import os
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# --- 1. Configuração Inicial: Modelo e Tokenizer ---

print("Carregando modelo e tokenizer...")
model_name = "Salesforce/codet5-base"

# Carrega o tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Carrega o modelo base (CodeT5)
# device_map="auto": Distribui o modelo automaticamente pela GPU (ou CPU se não houver GPU)
# Removido load_in_8bit=True pois bitsandbytes não está instalado
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name,
    device_map="auto"
)

# --- 2. Configuração do LoRa (PEFT) ---

print("Configurando o LoRa...")
# Esta é a configuração para o PEFT (Parameter-Efficient Fine-Tuning) usando LoRa
lora_config = LoraConfig(
    # O "rank" das matrizes de adaptação. Menor = menos parâmetros treináveis.
    r=16,
    lora_alpha=32,  # Um fator de escala (regra comum: 2x o 'r')
    # Aplicar LoRa às camadas de Query (q) e Value (v) da atenção
    target_modules=["q", "v"],
    lora_dropout=0.05,  # Dropout para os adaptadores LoRa
    bias="none",  # Não treinar os bias
    # ESSENCIAL: Indica que é um modelo Seq2Seq (Encoder-Decoder)
    task_type=TaskType.SEQ_2_SEQ_LM
)

# "Embrulha" o modelo base com a configuração do LoRa
peft_model = get_peft_model(model, lora_config)

# Imprime um resumo de quantos parâmetros são treináveis (será um número muito baixo!)
print("\nParâmetros treináveis após aplicar o LoRa:")
peft_model.print_trainable_parameters()


# --- 3. Criação de Dados Fictícios (Dummy Data) ---
# Para que o código funcione, precisamos de alguns dados de exemplo.
# Vamos fingir que estamos "traduzindo" Python para um comentário em inglês.

print("\nCriando dados fictícios...")
# Estrutura correta: dicionário com listas de mesma tamanho
train_data = {
    "input": ["def hello_world():", "import os", "x = 10"],
    "output": ["Function that prints hello world", "Import operating system module", "Variable x equals 10"]
}

eval_data = {
    "input": ["print('test')", "for i in range(5):"],
    "output": ["Print test string", "Loop from 0 to 4"]
}

# Converte o dicionário Python para um objeto Dataset da biblioteca 'datasets'
train_dataset = Dataset.from_dict(train_data)
eval_dataset = Dataset.from_dict(eval_data)


# --- 4. Função de Tokenização ---
# Precisamos de uma função para converter nosso texto em "input_ids" que o modelo entende.

def tokenize_function(examples):
    # Modelos T5 exigem um prefixo de tarefa.
    prefix = "translate Python to English: "
    inputs = [prefix + ex for ex in examples["input"]]
    targets = [ex for ex in examples["output"]]

    # Tokeniza as entradas
    model_inputs = tokenizer(inputs, max_length=128,
                             truncation=True, padding="max_length")

    # Tokeniza as saídas (labels)
    labels = tokenizer(targets, max_length=128,
                       truncation=True, padding="max_length")

    # Define os 'labels' para o decoder
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# Aplica a função de tokenização a todo o dataset
print("Tokenizando os dados...")
tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_eval_dataset = eval_dataset.map(tokenize_function, batched=True)

print("Dados tokenizados com sucesso.")


# --- 5. Configuração do Treinador (Trainer) ---

print("Configurando o Trainer...")
# O DataCollator é responsável por criar os lotes (batches) de dados
data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=peft_model
)

# Criar diretório de saída
output_dir = os.path.abspath("codet5-lora-finetuned")
os.makedirs(output_dir, exist_ok=True)

# Argumentos de treinamento
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,  # Pasta para salvar o modelo
    auto_find_batch_size=True,  # Encontra o maior batch size que cabe na memória
    # Taxa de aprendizado (comum ser mais alta no LoRa)
    learning_rate=1e-3,
    # Número de épocas (1 é o suficiente para o demo)
    num_train_epochs=1,
    logging_steps=1,            # Registrar log a cada passo
    # Batch size (para garantir que funcione se auto_find falhar)
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    eval_strategy="epoch",  # Avaliar no final de cada época
    report_to="none",  # Desabilita TensorBoard para evitar erros de diretório
)

# Cria o objeto Seq2SeqTrainer
trainer = Seq2SeqTrainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_eval_dataset,
    data_collator=data_collator,
)


# --- 6. Treinar! ---
print("\n--- Iniciando o Treinamento ---")
# Esta função inicia o fine-tuning.
# Apenas os pesos do LoRa (os adaptadores) serão atualizados.
trainer.train()
print("--- Treinamento Concluído ---")


# --- 7. Salvar o Modelo ---
# Importante: Isso salva apenas os adaptadores LoRa, não o modelo base inteiro.
# O resultado é uma pasta muito pequena (alguns Megabytes).
print("Salvando os adaptadores do modelo...")
trainer.save_model("meus-adaptadores-codet5-lora")
print("Modelo salvo com sucesso em 'meus-adaptadores-codet5-lora'")
