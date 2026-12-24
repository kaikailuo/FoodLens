"""Round2 prompt-only CPU regressions: no model downloads, loads or training."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from foodlens.extensions import get_nutrition_prompt, qwen_messages, PROMPT_IDS
from foodlens import commands,qwen_training

P2=('When food is present in the image, make a best-effort prediction of the food items and estimate their weights and meal-level nutrition values.\n\n'
    'Do not return an empty items array or an all-zero record merely because the exact food names, weights, or nutrition values are uncertain. Return an empty items array only when no food can reasonably be identified.')
P3=('If the exact ingredient name cannot be determined confidently, use the most specific food category that can reasonably be supported by the image. A plausible broader food category is preferable to omitting an identifiable food item merely because its exact subtype is uncertain.')
E3B=('Inspect this RGB meal image and identify the visible food ingredients. Return exactly one JSON object with items (each with name and weight_g), total_weight_g, total_calories_kcal, protein_g, fat_g, carbohydrate_g. Use finite nonnegative numbers, grams except kcal for calories, and no extra fields. If food is visible, identify at least one visible food ingredient. Do not use an empty items array to avoid prediction. Do not replace predictions with all-zero numbers. If a precise ingredient cannot be determined, use a broader food category. Estimate weight and nutrition conservatively. Do not invent invisible ingredients to satisfy the nonempty requirement.')

class Round2PromptTests(unittest.TestCase):
    def test_exact_appended_text_and_isolation(self):
        p0,p1=get_nutrition_prompt(),get_nutrition_prompt('P1-Core-v1')
        self.assertEqual(get_nutrition_prompt('P2-Completion'),p0+'\n\n'+P2)
        self.assertEqual(get_nutrition_prompt('P3-Granularity'),p1+'\n\n'+P3)
        self.assertEqual(get_nutrition_prompt('P4-E3b'),E3B)
        self.assertIn(E3B,(Path(__file__).parents[1]/'PROMPT_VALIDATION_STAGE1.md').read_text())
        self.assertEqual(get_nutrition_prompt(),p0)
        self.assertEqual(get_nutrition_prompt('P1-Core-v1'),p1)
        self.assertEqual(qwen_messages(None)[0]['content'][1]['text'],p0)

    def test_new_cli_ids_forward_and_default_unchanged(self):
        parser=argparse.ArgumentParser();commands.add_commands(parser.add_subparsers())
        args=['qwen-predict','--qwen-config','q.json','--manifest','m.jsonl','--out','out']
        self.assertEqual(parser.parse_args(args).prompt_id,'P0')
        for pid in PROMPT_IDS:
            options=parser.parse_args(args+['--prompt-id',pid,'--split','val'])
            with patch.object(qwen_training,'load_qwen_config'),patch.object(qwen_training,'qwen_predict_file') as predict:
                options.function(options)
                self.assertEqual(predict.call_args.kwargs,{'prompt_id':pid,'split':'val'})

if __name__=='__main__':unittest.main()
