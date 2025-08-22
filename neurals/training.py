from .trainer import VECTrainer


def main():
    """Simple training script"""
    trainer = VECTrainer(
        total_steps=50000,  # Start smaller on CPU, can increase if performance allows
        n_envs=8,  # 4-8 parallel environments work well on modern CPUs
        batch_size=128,  # Smaller batches for CPU memory efficiency
        seed=42,
    )

    try:
        trainer.setup()
        trainer.train("simple_test")
        trainer.evaluate("data/save/results/simple_test/final_policy.pth")
    finally:
        trainer.cleanup()


if __name__ == "__main__":
    main()
