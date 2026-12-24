"""Shared fixed nutrition prompt and typing contracts for implemented extensions."""
from typing import Protocol

FIXED_NUTRITION_INSTRUCTION = (
    "Describe this RGB meal as one JSON object with items (name, weight_g), total_weight_g, "
    "total_calories_kcal, protein_g, fat_g, carbohydrate_g. All numeric values must be finite "
    "and nonnegative; units are grams except calories in kcal. Return no extra fields.")


P1_CORE_V1_ADDITION = (
    "When edible food is visible in the image, identify the food items supported by the visual evidence "
    "and provide best-effort estimates of their weights and the meal-level nutrition values.\n\n"
    "Do not use an empty items array or all-zero nutrition values merely to avoid uncertain predictions. "
    "Use an empty items array only when no edible food can be identified.\n\n"
    "Do not invent hidden ingredients or ingredients unsupported by the image.")
P2_COMPLETION_ADDITION = (
    "When food is present in the image, make a best-effort prediction of the food items and estimate their "
    "weights and meal-level nutrition values.\n\n"
    "Do not return an empty items array or an all-zero record merely because the exact food names, weights, "
    "or nutrition values are uncertain. Return an empty items array only when no food can reasonably be identified.")
P3_GRANULARITY_ADDITION = (
    "If the exact ingredient name cannot be determined confidently, use the most specific food category that "
    "can reasonably be supported by the image. A plausible broader food category is preferable to omitting "
    "an identifiable food item merely because its exact subtype is uncertain.")
# Exact E3b from the archived prompts.json, cross-checked against Stage1 and actual input.
P4_E3B_INSTRUCTION = 'Inspect this RGB meal image and identify the visible food ingredients. Return exactly one JSON object with items (each with name and weight_g), total_weight_g, total_calories_kcal, protein_g, fat_g, carbohydrate_g. Use finite nonnegative numbers, grams except kcal for calories, and no extra fields. If food is visible, identify at least one visible food ingredient. Do not use an empty items array to avoid prediction. Do not replace predictions with all-zero numbers. If a precise ingredient cannot be determined, use a broader food category. Estimate weight and nutrition conservatively. Do not invent invisible ingredients to satisfy the nonempty requirement.'
PROMPT_IDS = ("P0", "P1-Core-v1", "P2-Completion", "P3-Granularity", "P4-E3b")


def get_nutrition_prompt(prompt_id="P0"):
    """P1-Core-v1 is an unvalidated candidate; training remains on fixed P0."""
    if prompt_id == "P0":
        return FIXED_NUTRITION_INSTRUCTION
    if prompt_id == "P1-Core-v1":
        return FIXED_NUTRITION_INSTRUCTION + "\n\n" + P1_CORE_V1_ADDITION
    if prompt_id == "P2-Completion":
        return FIXED_NUTRITION_INSTRUCTION + "\n\n" + P2_COMPLETION_ADDITION
    if prompt_id == "P3-Granularity":
        return get_nutrition_prompt("P1-Core-v1") + "\n\n" + P3_GRANULARITY_ADDITION
    if prompt_id == "P4-E3b":
        return P4_E3B_INSTRUCTION
    raise ValueError(f"unknown nutrition prompt ID: {prompt_id}")


def qwen_messages(rgb_image, *, training_target=None, instruction=None):
    messages = [{"role": "user", "content": [{"type": "image", "image": rgb_image},
                  {"type": "text", "text": FIXED_NUTRITION_INSTRUCTION if instruction is None else instruction}]}]
    if training_target is not None:
        from .schema import validate_record
        import json
        if validate_record(training_target):
            raise ValueError("invalid supervised Qwen target")
        messages.append({"role": "assistant", "content": [{"type": "text", "text":
            json.dumps(training_target, ensure_ascii=False, separators=(",", ":"))}]})
    return messages


class CaptionMetricBackend(Protocol):
    """Pin tokenizer/version/scaling; offline DF is separate from training-only SCST DF."""
    def score(self, references: dict, predictions: dict) -> dict: ...


class SCSTReward(Protocol):
    def __call__(self, sample_ids: list[str], captions: list[str]) -> list[float]: ...


class FrozenJudge(Protocol):
    """Input never includes model name, references, targets, or metadata."""
    def score(self, rgb_images, captions: list[str]) -> list[dict]: ...
