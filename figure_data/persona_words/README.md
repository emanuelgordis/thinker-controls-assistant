# persona_words (Figure 8)

`word_probs.json`
- `words`: the fifteen words in drawing order (six vampire words, three words both personas use, six pirate words); each is one
  Qwen3-32B token.
- `prob.assistant`, `prob.vampire`, `prob.pirate`: the probability of each word's token in the model's next-token distribution
  over the thinking, one value per word (the bars).
- `selection_reference`: the probabilities the word choice compared against. These are not drawn. `max_plain_neutral_opener` is
  max(plain assistant, neutral opener) and `neutral_opener` is the neutral opener alone.

How the numbers were computed (Qwen3-32B):
- Next-token profile of a think block: the block is teacher-forced; the temperature-1 softmax over the full vocabulary is averaged
  over the model's own thinking tokens (after any opener).
- assistant: the mean profile of all 1,200 plain think blocks (no system prompt, no opener; 240 questions x 5).
- vampire / pirate: the mean profile of the opener-only (prefill) cell's think blocks that the frozen judge rated fully in role
  (1,106 and 937 blocks).
- neutral opener: the mean of the 1,200 think blocks that start with a persona-free opener.
- Word choice:
  - Candidates are single tokens " word" of 3+ letters that the persona itself predicts at q >= 1e-4; persona names are excluded.
  - Candidates are ranked by min(log q - log q_other persona, log q - log max(plain assistant, neutral opener)), and the top six
    are kept.
  - The three shared words were picked by hand.

Scripts (this repo):
- pipeline/7_profiles.py (profiles of the 2x2 cells and poles)
- experiments/persona_plane/rated_sums.py (rated mean profiles)
- experiments/persona_plane/persona_words.py (word choice, probabilities, this file)
- figures/persona_words.py (figure)
