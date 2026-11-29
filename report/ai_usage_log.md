# AI Usage Log (report Section 10)

Everyone adds a row each time AI is used. The brief (§20–22) asks for: the tool, the
purpose, the project component, and **how the output was verified**. Also record
mistakes the AI made and the decisions **you** made.

| Date | Who | AI tool | Purpose | Project component | What the AI produced | How it was verified / what we changed |
|---|---|---|---|---|---|---|
| 2026-11-26 | (name) | Claude (Claude Code, Opus 5.5) | Check the proposal against the final project brief | Planning | List of gaps: data bias/limitations, loss function, precision metric, gradient analysis, robustness test, memory cost, research questions, crop step in the app, AI log | Compared each point with brief §5, §7, §11, §12, §15, §16, §18 and §20 |
| 2026-11-26 | (name) | Claude (Claude Code) | Folder structure and work split for 3 members | Project organisation | Folder layout with file owners, hand-off files, order of work | Agreed with team (fill in) |
| 2026-11-26 | (name) | Claude (Claude Code) | Write the PyTorch code | `src/`, `scripts/`, `configs/` | Data pipeline, 3 models, training loop with logging, evaluation, robustness test, Grad-CAM | Ran every script on the real dataset; smoke-tested 2 epochs per model; checked parameter counts (baseline 618,787, ResNet 2,795,811, MobileNetV3-small 1,520,931); all results come from these runs (`results/`) |
| 2026-11-26 | (name) | Claude (Claude Code) | Data audit | Data preparation | Found that 1,655 images are crops cut from 491 multi-fish photos (up to 13 crops per photo), and that each freshness class was photographed on its own capture days | Checked file names and the near-duplicate image grid by eye. **Decision:** split by photo instead of by image, so crops of one photo never end up in both train and test (an image-level split would have shared 301 photos) |
| 2026-11-26 | (name) | Claude (Claude Code) | Fill gaps the proposal left open | Experimental design | Momentum 0.9 for group C SGD; early-stopping patience 7 for group E; rule for combining the best group values; deployment selection rule | Written in config files and the report so the choices are visible and can be changed |
| 2026-11-26 | (name) | Claude (Claude Code) | Build the Gradio app | Application | `app/app.py`, `app/inference.py` | Ran locally and tested in a browser. **AI mistake found:** turning the brush off in Gradio 6 also hides the crop tool, so the brush was left on with a "don't draw" note |
| 2026-11-26 | (name) | Claude (Claude Code) | Draft the technical report | Report | First draft of all 10 sections from the actual result files | **To do by the team:** read every section, check every number against `results/`, rewrite in your own words |
| 2026-11-29 | (name) | Claude (Claude Code, Opus 5.5) | Improve the three models (more epochs, learning rate, input size) | `scripts/run_improve.py`, `configs/improve_*.yaml`, `src/data.py`, `src/train.py`, `src/evaluate.py` | 3-stage experiment chosen on validation; fix so validation/test use the model's `img_size`; results in `results/improve/` | Smoke-tested all 3 models at 224 px before the full run; all numbers come from `results/improve/`. **AI mistakes found:** validation and test were always resized to 128 px, so a larger `img_size` would have been evaluated at the wrong size (fixed); first concluded that 224 px does not help ResNet, but that run had hit the 50-epoch cap, and with 100 epochs it became the best model. **Our decisions:** cut the plan from 14 to 8 runs (dropped 150 epochs, lr 3e-5, 160 px) to save time; ran the ResNet 224 px / 100-epoch follow-up after seeing other test scores (reported as such) |

## Reflection (fill in before submission)

- Which parts did the AI help most with, and why did we use it there?
- What did we check ourselves, and how?
- What did the AI get wrong or leave out, and what did we decide instead?
- Can each member explain the code and results for their part without the AI?
