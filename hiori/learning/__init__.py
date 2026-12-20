"""Learning and adapter lifecycle helpers for PROJECT-HIORI."""

from hiori.learning.adapter_registry import AdapterEntry, AdapterRegistry, AdapterStatus
from hiori.learning.dream_dataset_generator import DreamDatasetGenerator, DreamDatasetRecord, format_training_text
from hiori.learning.eval_sets import EvalCase, EvalSet, load_eval_sets
from hiori.learning.qlora_trainer import QloraTrainer, QloraTrainingResult
from hiori.learning.sleep_consolidation import SleepCycleManager, SleepCycleResult

__all__ = [
    "AdapterEntry",
    "AdapterRegistry",
    "AdapterStatus",
    "DreamDatasetGenerator",
    "DreamDatasetRecord",
    "EvalCase",
    "EvalSet",
    "QloraTrainer",
    "QloraTrainingResult",
    "SleepCycleManager",
    "SleepCycleResult",
    "format_training_text",
    "load_eval_sets",
]
