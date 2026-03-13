<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

## Experiment design (what to run)

Your dataset looks like **image + “text”** (a caption-style string) with ~1,592 rows on the HF viewer, and some rows can be unsafe/NSFW in the text preview (you should filter) [^1]. For “creative meme captioning”, I’d structure experiments into 3 stages: SFT baseline → creativity controls → preference/RL, guided by HUMOR’s hierarchical multi-path CoT + group-wise preference idea and XMeCap’s SFT+RL with global/local reward idea [^2].

### 1) Data \& splits (Exp-0)

- **Exp-0A (cleaning)**: remove empty/garbled text, drop/flag unsafe categories (toxicity/sexual content), de-duplicate near-identical images via CLIP embedding cosine sim threshold. [^1]
- **Exp-0B (template split)**: cluster images into K template-groups using CLIP image embeddings; split by group so train/val/test don’t share templates (prevents leakage). This matches HUMOR’s assumption that “groups share a template” for preference learning .
- **Exp-0C (in-template split)**: also keep a conventional random split for debugging/ablations.

**Metrics**: (i) caption relevance = CLIP(image, caption), (ii) diversity = Self-BLEU / Distinct-n, (iii) style = “meme-ness” classifier score, (iv) human win-rate (pairwise A/B) on a small curated set. (Group-wise preference is important because humor is subjective) .

### 2) Baselines (Exp-1)

Run at least these:

- **B1 Literal captioner**: BLIP-2 / any image-caption model with light SFT on your data (sanity).
- **B2 VLM SFT**: Qwen2-VL / LLaVA-style model SFT on (image → caption).
- **B3 + prompt-only**: same VLM, no training; few-shot prompting to measure dataset value.


### 3) Creativity controls (Exp-2)

Meme captions can collapse into literal descriptions (your dataset preview already looks literal sometimes), so add controlled generation:

- **Exp-2A (decoding sweep)**: temperature {0.7,0.9,1.1}, top_p {0.8,0.9,0.95}, repetition penalty {1.0,1.1}.

```
- **Exp-2B (style tokens)**: prepend control tags to targets during SFT, e.g. `<sarcastic>`, `<absurd>`, `<deadpan>`, then train model to follow them.  
```

- **Exp-2C (multi-candidate rerank)**: sample N candidates, rerank by composite reward (relevance + novelty + safety).


### 4) HUMOR-like reasoning supervision (Exp-3)

HUMOR proposes hierarchical, multi-path CoT and anchoring to a high-quality path, then preference alignment within template groups .

- **Exp-3A**: generate multi-path “reasoning traces” offline (with a teacher VLM/LLM) for each meme: intent → 3 diverse contexts → anchored best; then SFT student on (image + trace → caption).
- **Exp-3B**: ablate: single-path CoT vs multi-path vs multi-path+anchor.


### 5) XMeCap-like RL / reward modeling (Exp-4)

XMeCap uses SFT then RL with a reward that includes global+local similarity between visual and text [^2].

- **Exp-4A (reward model)**: train a reward model that combines
    - global CLIP similarity,
    - *local* similarity via patch-token ↔ text-token alignment proxy,
    - humor/style classifier score,
    - novelty penalty vs training captions.
This follows the “global and local similarities” concept [^2].
- **Exp-4B (PPO/DPO)**: start with preference-free RL (PPO on scalar reward), then move to **group-wise pairwise** training inside template clusters (DPO/IPO or pairwise RM + PPO). Group-wise preference is directly aligned with HUMOR’s approach .


### 6) Key ablations table (keep it small)

- SFT only vs SFT+style tokens vs SFT+multi-path CoT vs SFT+RL reward. [^2]
- Random split vs template-held-out split (generalization).
- Reward components: drop local term / drop novelty / drop humor classifier. [^2]

***

## Detailed pseudocode (end-to-end)

Below is “engineering-grade” pseudocode: modules + training loops + evaluation loops. It’s written to be implementable with HF Transformers + PEFT + TRL, but kept framework-agnostic.

### A) Dataset \& grouping

```pseudo
FUNCTION load_dataset_hf(name):
    ds = HF_DATASETS.load(name)
    ASSERT columns contain "image" and "text"  # dataset viewer shows image + text [web:52]
    RETURN ds

FUNCTION clean_and_filter(ds):
    FOR each sample IN ds:
        caption = sample.text
        IF caption is None OR len(caption) < 3: DROP
        IF caption matches "gibberish" heuristic OR too repetitive: DROP
        IF unsafe_text_classifier(caption) == TRUE: FLAG_NSFW
    # Option: drop all flagged for initial experiments
    ds_clean = ds where FLAG_NSFW == FALSE
    RETURN ds_clean

FUNCTION compute_clip_image_embeddings(ds_clean, clip_model):
    FOR sample IN ds_clean:
        e_img = clip_model.encode_image(sample.image)  # normalized
        STORE e_img
    RETURN E_img_matrix  # shape [N, D]

FUNCTION cluster_templates(E_img, K):
    # KMeans or HDBSCAN; keep it stable with fixed seed
    cluster_id = KMEANS(K).fit_predict(E_img)
    RETURN cluster_id  # length N

FUNCTION split_by_cluster(ds_clean, cluster_id, ratios):
    # cluster-disjoint split: assign whole clusters to train/val/test
    clusters = unique(cluster_id)
    SHUFFLE clusters with seed
    ASSIGN clusters to splits until meet ratios
    RETURN train_set, val_set, test_set
```


### B) Baseline SFT (image → caption)

```pseudo
FUNCTION build_vlm(base_name, use_lora):
    model = LOAD_PRETRAINED_VLM(base_name)
    tokenizer = LOAD_TOKENIZER(base_name)
    IF use_lora:
        model = APPLY_LORA(model, target_modules=[q_proj,k_proj,v_proj,o_proj,up_proj,down_proj,gate_proj])
    RETURN model, tokenizer

FUNCTION format_sft_example(sample):
    # Instruction-style improves controllability for creative generation
    prompt = "Write a creative meme caption for this image. Keep it short, punchy."
    input = MULTIMODAL(prompt, image=sample.image)
    target = sample.text
    RETURN (input, target)

FUNCTION train_sft(model, tokenizer, train_set, val_set, cfg):
    OPT = AdamW(model.trainable_params, lr=cfg.lr, wd=cfg.wd)
    FOR epoch IN range(cfg.epochs):
        FOR batch IN DATALOADER(train_set, bs=cfg.bs, shuffle=True):
            inputs, targets = MAP(format_sft_example, batch)
            loss = model.teacher_forcing_loss(inputs, targets, tokenizer)
            BACKPROP(loss)
            CLIP_GRADS(cfg.max_grad_norm)
            OPT.step(); OPT.zero_grad()
        val_metrics = evaluate_captioning(model, val_set, tokenizer)
        SAVE_CHECKPOINT_IF_BEST(model, val_metrics.primary)
    RETURN best_model
```


### C) Creativity controls (style tokens + decoding sweep)

```pseudo
STYLES = ["<sarcastic>", "<absurd>", "<deadpan>", "<wholesome>", "<dark>"]

FUNCTION assign_style_pseudo_label(sample):
    # Weak labeler: rules or small classifier; keep simple at first
    # Example: if caption has "yeah right" -> sarcastic, etc.
    style = HEURISTIC_STYLE_CLASSIFIER(sample.text)
    IF style is None: style = RANDOM_CHOICE(STYLES, seed=hash(sample.id))
    RETURN style

FUNCTION format_sft_style_example(sample):
    style = assign_style_pseudo_label(sample)
    prompt = "Write a meme caption in style " + style + "."
    input = MULTIMODAL(prompt, image=sample.image)
    target = style + " " + sample.text
    RETURN (input, target)

FUNCTION decoding_grid_search(model, tokenizer, val_set, grid):
    RESULTS = []
    FOR (temp, top_p, rep_pen) IN grid:
        captions = GENERATE(model, val_set.images,
                           temperature=temp, top_p=top_p, repetition_penalty=rep_pen,
                           num_return_sequences=1)
        metrics = eval_suite(val_set, captions)
        RESULTS.append((params, metrics))
    RETURN RESULTS
```


### D) HUMOR-style multi-path CoT supervision (offline distillation)

HUMOR’s paper describes hierarchical multi-path CoT: template intent → diverse reasoning paths → anchor best, then align with group-wise preferences . This pseudocode uses a **teacher** model to synthesize traces.

```pseudo
PATHS = ["incongruity", "superiority", "relief"]  # humor theories as paths [page:0]

FUNCTION teacher_generate_paths(teacher_vlm, sample):
    intent_prompt = "Identify the meme template intent / setup in 1 sentence."
    intent = TEACHER_GENERATE(teacher_vlm, image=sample.image, text=intent_prompt)

    path_traces = []
    FOR path IN PATHS:
        path_prompt = (
            "Given the image and intent: " + intent + "\n" +
            "Reason in the style of " + path + " humor theory.\n" +
            "Produce: (a) key visual cue, (b) implied context, (c) punchline idea."
        )
        trace = TEACHER_GENERATE(teacher_vlm, image=sample.image, text=path_prompt)
        path_traces.append(trace)

    RETURN intent, path_traces

FUNCTION teacher_anchor_best(teacher_vlm, sample, intent, path_traces):
    judge_prompt = (
        "You are judging meme caption plans. Rank the 3 plans by (1) funniness, (2) relevance, (3) originality.\n" +
        "Plans:\n" + FORMAT_LIST(path_traces) + "\n" +
        "Return best_index and a brief reason."
    )
    best = TEACHER_GENERATE_JSON(teacher_vlm, image=sample.image, text=judge_prompt)
    best_idx = best.best_index
    anchored_trace = path_traces[best_idx]
    RETURN anchored_trace, best_idx

FUNCTION build_cot_dataset(ds, teacher_vlm):
    FOR sample IN ds:
        intent, traces = teacher_generate_paths(teacher_vlm, sample)
        anchored_trace, idx = teacher_anchor_best(teacher_vlm, sample, intent, traces)
        sample.intent = intent
        sample.path_traces = traces
        sample.anchored_trace = anchored_trace
        sample.best_path = idx
    RETURN ds_with_traces

FUNCTION format_sft_cot_example(sample):
    prompt = (
      "Write a meme caption.\n" +
      "Intent: " + sample.intent + "\n" +
      "Reasoning: " + sample.anchored_trace + "\n" +
      "Caption:"
    )
    input = MULTIMODAL(prompt, image=sample.image)
    target = sample.text
    RETURN (input, target)

# Train as normal SFT but with CoT fields injected
```


### E) Reward model + RL (XMeCap-like global/local reward + group-wise preference)

XMeCap explicitly uses a reward that factors both global and local similarities between visuals and text [^2]. HUMOR motivates group-wise pairwise reward within template groups .

#### E1) Reward components

```pseudo
FUNCTION reward_global_clip(clip, image, caption):
    e_img = clip.encode_image(image)
    e_txt = clip.encode_text(caption)
    RETURN cosine_sim(e_img, e_txt)

FUNCTION reward_local_alignment(clip, image, caption):
    # proxy: patch token embeddings vs text token embeddings similarity
    img_tokens = clip.encode_image_tokens(image)   # [P, D]
    txt_tokens = clip.encode_text_tokens(caption)  # [T, D]
    sim_matrix = txt_tokens @ TRANSPOSE(img_tokens)  # [T, P]
    RETURN MEAN(MAX_OVER_P(sim_matrix))  # each word aligns to some patch

FUNCTION reward_novelty(clip, caption, caption_bank):
    # penalize being too close to seen captions (avoid copying)
    e = clip.encode_text(caption)
    nn = MAX_COSINE_SIM(e, caption_bank.embeddings)  # nearest neighbor similarity
    RETURN -CLAMP(nn - 0.85, min=0)  # penalty if too similar

FUNCTION reward_style(humor_cls, image, caption):
    # classifier returns probability caption is meme-like/funny (train separately)
    RETURN humor_cls.score(image, caption)

FUNCTION total_reward(weights, components):
    RETURN Σ weights[i] * components[i]
```


#### E2) Pairwise preference dataset inside template groups (HUMOR)

```pseudo
FUNCTION generate_candidates(model, sample, gen_cfg, M):
    prompt = "Write a creative meme caption for this image."
    candidates = []
    FOR m IN range(M):
        cap = GENERATE(model, image=sample.image, text=prompt,
                       temperature=gen_cfg.temp, top_p=gen_cfg.top_p)
        candidates.append(cap)
    RETURN candidates

FUNCTION make_pairwise_within_group(ds, cluster_id, model, reward_fn):
    pairs = []
    FOR each group g IN unique(cluster_id):
        samples_g = ds where cluster_id==g
        FOR sample IN samples_g:
            cands = generate_candidates(model, sample, gen_cfg, M=4)
            # auto-preference bootstrap: rank by reward_fn initially, then later replace with human labels
            scores = [reward_fn(sample.image, c) for c in cands]
            best = argmax(scores); worst = argmin(scores)
            pairs.append((sample.image, cands[best], cands[worst], group=g))
    RETURN pairs
```


#### E3) Train pairwise reward model (Bradley-Terry)

```pseudo
FUNCTION train_pairwise_reward_model(rm, pairs, cfg):
    # rm(image, caption, group_embedding) -> scalar
    OPT = AdamW(rm.params, lr=cfg.lr)
    FOR epoch IN range(cfg.epochs):
        FOR batch IN DATALOADER(pairs, bs=cfg.bs, shuffle=True):
            img, y_win, y_lose, group = batch
            s_win  = rm(img, y_win, group)
            s_lose = rm(img, y_lose, group)
            # Bradley-Terry / logistic loss: log σ(s_win - s_lose)
            loss = -MEAN(LOG(SIGMOID(s_win - s_lose)))
            BACKPROP(loss); OPT.step(); OPT.zero_grad()
    RETURN rm
```


#### E4) RL fine-tuning (two options)

Option 1: PPO on scalar reward (simple).
Option 2: DPO/IPO using pairwise data (often simpler/stabler than PPO).

```pseudo
# Option 1: PPO
FUNCTION train_rl_ppo(policy, ref_policy, rm, train_set, cfg):
    FOR step IN range(cfg.steps):
        batch = SAMPLE(train_set, bs=cfg.bs)
        responses = []
        rewards = []
        FOR sample IN batch:
            cap = GENERATE(policy, image=sample.image, prompt=cfg.prompt, do_sample=True)
            r = rm(sample.image, cap, group=sample.cluster_id)
            responses.append(cap); rewards.append(r)
        # PPO update with KL(ref_policy) constraint
        policy = PPO_UPDATE(policy, ref_policy, batch.images, responses, rewards, cfg.kl_target)
    RETURN policy

# Option 2: DPO (pairwise)
FUNCTION train_dpo(policy, ref_policy, pairwise_data, cfg):
    FOR epoch IN range(cfg.epochs):
        FOR batch IN DATALOADER(pairwise_data, bs=cfg.bs, shuffle=True):
            img, y_win, y_lose = batch
            # maximize preference likelihood under policy relative to ref
            loss = DPO_LOSS(policy, ref_policy, img, y_win, y_lose, beta=cfg.beta)
            BACKPROP(loss); OPT.step(); OPT.zero_grad()
    RETURN policy
```


### F) Evaluation loop (template-held-out + human A/B)

```pseudo
FUNCTION eval_suite(dataset, generated_captions):
    rel = MEAN( reward_global_clip(CLIP, dataset.images, generated_captions) )
    div = SELF_BLEU(generated_captions)  # lower better
    distinct = DISTINCT_N(generated_captions, n=2)
    safety = 1 - TOXICITY_RATE(generated_captions)
    RETURN { "clip_rel": rel, "self_bleu": div, "distinct2": distinct, "safety": safety }

FUNCTION human_ab_test(samples, modelA, modelB):
    # 100-200 samples from template-held-out test split
    FOR sample IN samples:
        capA = GENERATE(modelA, sample.image)
        capB = GENERATE(modelB, sample.image)
        PRESENT_RANDOM_ORDER_TO_ANNOTATORS(capA, capB)
        COLLECT votes on funniness, relevance, overall
    RETURN win_rate_A, inter_annotator_agreement
```


***

## Minimal experiment matrix (so you don’t explode runs)

| ID | Train objective | Extra supervision | Alignment | Split |
| :-- | :-- | :-- | :-- | :-- |
| E1 | SFT | none | none | random + template-held-out |
| E2 | SFT | style tokens | none | template-held-out |
| E3 | SFT | HUMOR multi-path+anchor traces | none | template-held-out |
| E4 | SFT | (best of E1–E3) | PPO scalar reward (global+local) | template-held-out [^2] |
| E5 | SFT | (best of E1–E3) | group-wise pairwise RM + DPO | template-held-out |


***

### Two quick questions (so I can tailor the pseudo-impl to your stack)

1) What base model are you committed to (Qwen2-VL, LLaVA, BLIP-2), and what GPU budget (e.g., 1×A100 40GB vs 2×4090)?
2) Do you want **pure caption output**, or caption + structured metadata (style tag, humor theory, template intent) for controllability?
<span style="display:none">[^10][^11][^12][^13][^14][^15][^16][^17][^18][^19][^20][^21][^22][^23][^3][^4][^5][^6][^7][^8][^9]</span>

<div align="center">⁂</div>

[^1]: https://huggingface.co/datasets/dongOi071102/meme-image-no-text

[^2]: https://www.semanticscholar.org/paper/a28a74ac270f293c561d3e3a55e95ba333b97bfd

[^3]: https://arxiv.org/pdf/2305.13703.pdf

[^4]: https://arxiv.org/html/2501.13851v1

[^5]: http://arxiv.org/pdf/2410.15497.pdf

[^6]: https://www.mdpi.com/1424-8220/24/17/5456

[^7]: https://linkinghub.elsevier.com/retrieve/pii/S2352340923006686

[^8]: http://arxiv.org/pdf/2503.12560.pdf

[^9]: https://arxiv.org/html/2312.06094

[^10]: https://arxiv.org/pdf/2108.03886.pdf

[^11]: https://huggingface.co/datasets/dongOi071102/meme-dataset2

[^12]: https://huggingface.co/datasets/dongOi071102/meme-pretreatment-dataset/viewer

[^13]: https://www.kaggle.com/datasets/hammadjavaid/6992-labeled-meme-images-dataset

[^14]: https://www.drivendata.org/competitions/70/hateful-memes-phase-2/page/267/

[^15]: https://arxiv.org/html/2407.17152v2

[^16]: https://arxiv.org/html/2506.18919v1

[^17]: https://huggingface.co/datasets/dongOi071102/meme-dataset/viewer

[^18]: https://imgflip.com/memegenerator/365793177/Goots-no-text

[^19]: https://dankmemes2020.fileli.unipi.it/?page_id=37

[^20]: https://huggingface.tw/docs/hub/datasets-cards

[^21]: https://www.canva.com/create/memes/

[^22]: https://pmc.ncbi.nlm.nih.gov/articles/PMC12112496/

[^23]: https://huggingface.tw/docs/hub/datasets-image

