#!/usr/bin/env python3
"""
Fine-tune (LoRA) do encoder HF; lê train.encoder.yaml; salva adapters/...

Este script realiza fine-tuning do encoder CodeT5 usando LoRA (Low-Rank Adaptation)
para detecção de vulnerabilidades em código PHP.
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import json
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    prepare_model_for_kbit_training,
    PeftModel,
)
from datasets import load_dataset, Dataset as HFDataset
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
# import wandb  # Optional: uncomment if using Weights & Biases
from tqdm import tqdm


class VulnerabilityDataset(Dataset):
    """Dataset personalizado para dados de vulnerabilidade em formato JSONL"""

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_data(data_path)

    def _load_data(self, data_path: str):
        """Carrega dados do arquivo JSONL"""
        data = []
        if not os.path.exists(data_path):
            print(f"⚠️  Arquivo de dados não encontrado: {data_path}")
            print(f"📝 Criando dados de exemplo...")
            return self._create_sample_data()

        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data

    def _create_sample_data(self):
        """Cria dados de exemplo para teste"""
        return [
            {"text": "<?php echo $_GET['user']; ?>", "label": 1},  # XSS
            # SQL Injection
            {"text": "<?php $sql = \"SELECT * FROM users WHERE id = \" . $_GET['id']; ?>", "label": 1},
            # Safe
            {"text": "<?php echo htmlspecialchars($_GET['user']); ?>",
             "label": 0},
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item['text'],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(item.get('label', 0), dtype=torch.long)
        }


def load_config(config_path: str) -> Dict[str, Any]:
    """Carrega configuração do arquivo YAML"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model_config(model_config_path: str) -> Dict[str, Any]:
    """Carrega configuração do modelo"""
    if not os.path.exists(model_config_path):
        print(
            f"⚠️  Arquivo de configuração do modelo não encontrado: {model_config_path}")
        print(f"📝 Usando configuração padrão...")
        return {
            'encoder': {
                'model_id': 'Salesforce/codet5-base',
                'num_labels': 3,
                'max_len': 1536,
                'lora': {'enabled': True}
            }
        }

    with open(model_config_path, 'r') as f:
        return yaml.safe_load(f)


def compute_metrics(eval_pred):
    """Calcula métricas de avaliação"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


class EncoderTrainer:
    """Classe principal para treinamento do encoder com LoRA"""

    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.setup_environment()
        self.load_model_and_tokenizer()
        self.prepare_data()

    def setup_environment(self):
        """Configura ambiente de treinamento"""
        # Set seed for reproducibility
        seed = self.config.get('seed', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Setup device
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")

        # Load model config
        model_cfg_path = self.config.get(
            'model_cfg', 'ml-engine/configs/models.yaml')
        self.model_config = load_model_config(model_cfg_path)

    def load_model_and_tokenizer(self):
        """Carrega modelo e tokenizer"""
        encoder_cfg = self.model_config.get('encoder', {})
        model_id = encoder_cfg.get('model_id', 'Salesforce/codet5-base')
        num_labels = encoder_cfg.get('num_labels', 3)

        print(f"📦 Loading model: {model_id}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Load base model for sequence classification
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=num_labels,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )

        # Configure LoRA
        lora_enabled = encoder_cfg.get('lora', {}).get('enabled', True)
        if lora_enabled:
            print("🔧 Applying LoRA configuration...")
            self.apply_lora()

    def apply_lora(self):
        """Aplica configuração LoRA ao modelo"""
        # Prepare model for k-bit training if needed
        # self.model = prepare_model_for_kbit_training(self.model)

        # LoRA configuration
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            inference_mode=False,
            r=8,  # rank
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q", "v"],  # CodeT5 attention modules
            bias="none",
        )

        # Apply PEFT to model (type: ignore to suppress Pylance warning)
        peft_model = get_peft_model(self.model, peft_config)  # type: ignore
        self.model = peft_model
        self.model.print_trainable_parameters()

    def prepare_data(self):
        """Prepara datasets de treinamento e validação"""
        data_cfg = self.config.get('data', {})
        data_path = data_cfg.get('path', 'data/dataset.jsonl')
        max_seq_len = data_cfg.get('max_seq_len', 1536)

        print(f"📂 Loading data from: {data_path}")

        # Create dataset
        full_dataset = VulnerabilityDataset(
            data_path=data_path,
            tokenizer=self.tokenizer,
            max_length=max_seq_len
        )

        # Split into train/validation
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size

        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )

        print(f"📊 Train samples: {len(self.train_dataset)}")
        print(f"📊 Validation samples: {len(self.val_dataset)}")

    def train(self):
        """Executa o treinamento"""
        trainer_cfg = self.config.get('trainer', {})

        # Create directories
        output_dir = os.path.abspath("./results/encoder")
        logging_dir = os.path.abspath("./logs")
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(logging_dir, exist_ok=True)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=trainer_cfg.get('epochs', 3),
            per_device_train_batch_size=trainer_cfg.get('micro_batch_size', 1),
            per_device_eval_batch_size=trainer_cfg.get('micro_batch_size', 1),
            gradient_accumulation_steps=trainer_cfg.get('grad_accum_steps', 8),
            learning_rate=float(trainer_cfg.get('lr', 2e-5)),
            weight_decay=0.01,
            logging_dir=logging_dir,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            bf16=trainer_cfg.get(
                'precision', 'bf16') == 'bf16' and torch.cuda.is_available(),
            fp16=trainer_cfg.get(
                'precision', 'fp16') == 'fp16' and torch.cuda.is_available(),
            warmup_ratio=0.1,
            save_total_limit=2,
            report_to=["tensorboard"],  # Use "wandb" if wandb is configured
        )

        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        # Initialize Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        # Train
        print("\n🚀 Starting training...")
        train_result = trainer.train()

        # Evaluate
        print("\n📊 Evaluating...")
        eval_results = trainer.evaluate()

        print("\n✅ Training completed!")
        print(f"📈 Final metrics: {eval_results}")

        return trainer, train_result, eval_results

    def save_model(self, trainer, output_dir: str = "./adapters/encoder"):
        """Salva os adapters LoRA"""
        os.makedirs(output_dir, exist_ok=True)

        # Save LoRA adapters
        print(f"\n💾 Saving LoRA adapters to: {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        # Save training config
        config_path = os.path.join(output_dir, "training_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f)

        print(f"✅ Model saved successfully!")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune encoder with LoRA")
    parser.add_argument(
        '--config',
        type=str,
        default='ml-engine/configs/train_encoder.yaml',
        help='Path to training configuration file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./adapters/encoder',
        help='Directory to save LoRA adapters'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("🔥 IronCode2 - Encoder Fine-tuning with LoRA")
    print("=" * 60)

    # Initialize trainer
    encoder_trainer = EncoderTrainer(args.config)

    # Train
    trainer, train_result, eval_results = encoder_trainer.train()

    # Save model
    encoder_trainer.save_model(trainer, args.output_dir)

    print("\n" + "=" * 60)
    print("✨ Training pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
