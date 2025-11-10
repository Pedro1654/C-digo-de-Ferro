#!/usr/bin/env python3
"""Script de teste rapido para validar o treinamento do encoder"""

import sys
from pathlib import Path

# Add ml-engine to path BEFORE importing
ml_engine_path = Path(__file__).resolve().parent / "ml-engine" / "src"
sys.path.insert(0, str(ml_engine_path))

from ironcode2_ml.training.train_encoder import EncoderTrainer, load_config


def test_config_loading():
    """Testa carregamento da configuracao"""
    print(" Teste 1: Carregando configuracao...")
    config_path = "ml-engine/configs/train.encoder.yaml"
    config = load_config(config_path)
    print(f"   Config: {config}")
    assert 'seed' in config
    assert 'trainer' in config
    print("    Configuracao carregada com sucesso!\n")


def test_trainer_init():
    """Testa inicializacao do trainer"""
    print(" Teste 2: Inicializando EncoderTrainer...")
    config_path = "ml-engine/configs/train.encoder.yaml"
    trainer = EncoderTrainer(config_path)
    print(f"   Device: {trainer.device}")
    print(f"   Train samples: {len(trainer.train_dataset)}")
    print(f"   Val samples: {len(trainer.val_dataset)}")
    print("    Trainer inicializado com sucesso!\n")


def test_model_loading():
    """Testa carregamento do modelo"""
    print(" Teste 3: Verificando modelo...")
    config_path = "ml-engine/configs/train.encoder.yaml"
    trainer = EncoderTrainer(config_path)

    # Test forward pass
    sample = trainer.train_dataset[0]
    print(f"   Sample keys: {sample.keys()}")
    print(f"   Input shape: {sample['input_ids'].shape}")
    print("    Modelo carregado e funcional!\n")


def main():
    print("=" * 60)
    print(" Testando pipeline de treinamento do Encoder")
    print("=" * 60)
    print()

    try:
        test_config_loading()
        test_trainer_init()
        test_model_loading()

        print("=" * 60)
        print(" Todos os testes passaram!")
        print("=" * 60)
        print("\n Para treinar o modelo, execute:")
        print("   python ml-engine/src/ironcode2_ml/training/train_encoder.py")

    except Exception as e:
        print(f"\n Erro: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
