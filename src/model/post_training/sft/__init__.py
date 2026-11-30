"""Supervised fine-tuning: trajectories in, supervised examples and a trainer out."""

from src.model.post_training.sft.trainer import SFTConfig as SFTConfig
from src.model.post_training.sft.trainer import SFTExample as SFTExample
from src.model.post_training.sft.trainer import SFTTrainer as SFTTrainer
from src.model.post_training.sft.trainer import (
    build_search_sft_example as build_search_sft_example,
)
