"""
Script to generate synthetic training data for testing the pipeline
Run this to create mock datasets before collecting real data
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_pipeline.dataset_generator import DatasetGenerator, DatasetManager
from utils.logger import setup_logging

logger = setup_logging("data_setup")


def setup_synthetic_data():
    """Generate synthetic datasets for all modalities"""
    logger.info("Starting synthetic data generation...")
    
    output_base = "data/raw"
    samples_per_condition = 50
    
    DatasetGenerator.generate_all_synthetic_data(
        output_base=output_base,
        samples_per_condition=samples_per_condition
    )
    
    manager = DatasetManager("data")
    stats = manager.get_dataset_stats()
    
    logger.info("Dataset statistics:")
    logger.info(f"Audio: {stats['audio']}")
    logger.info(f"Video: {stats['video']}")
    logger.info(f"Sensor: {stats['sensor']}")


if __name__ == "__main__":
    setup_synthetic_data()
    print("\n✓ Synthetic data generation complete!")
    print("Dataset is ready for training.")
    print("\nTo train models, run:")
    print("  python train_audio_model.py")
    print("  python train_video_model.py")
    print("  python train_sensor_model.py")
