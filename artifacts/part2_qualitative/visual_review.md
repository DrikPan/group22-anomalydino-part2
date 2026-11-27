# Part 2 difficult-case visual review

The five rows in `five_difficult_cases.png` were selected by a fixed rule from 8-shot, seed 0: choose each category's worst signed margin to its normal-training calibration threshold, then take the five worst distinct categories. The heatmap color range is fixed to 0–0.6 for display only. The black masks in normal rows correctly indicate no annotated defect.

- **pipe_fryum, normal, false positive:** high response covers part of the product's top edge and nearby background despite an all-zero ground-truth mask. This is a visible response to a normal image; the figure alone cannot isolate the underlying cause.
- **chewinggum, normal, false positive:** several bright spots on the gum and a strong response near its right edge trigger NG. The textured background also remains visible in the overlay.
- **candle, normal, false positive:** patch responses occur across the right-hand candle even though the ground-truth mask is empty.
- **cashew, anomalous, false negative:** three tiny marked defects occupy about 0.028% of pixels. The heatmap has weak localized response but the image score remains below the calibrated threshold, illustrating a small-defect decision failure.
- **fryum, normal, false positive:** a localized response near the product rim yields a score slightly above threshold, with no annotated defect.

Visual QA: all five input, mask and heatmap panels are legible; the displayed normal masks are black; the cashew mask contains small positive dots. The cases are descriptive test-set examples, not parameter-selection data. They do not establish that background or patch scale is the causal mechanism without further controlled experiments.
