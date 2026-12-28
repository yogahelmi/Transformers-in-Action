# Transformers in Action

Reproduksi kode dan pendalaman teori dari buku **_Transformers in Action_** karya Nicole Koenigstein (Manning, 2025).

Repositori ini berisi satu Jupyter Notebook untuk setiap bab buku. Setiap notebook memuat:

1. **Ringkasan bab**: poin-poin utama dalam bentuk tabel.
2. **Reproduksi kode**: semua *listing* dari buku, yang sudah diperbaiki bila ada salah cetak atau API yang usang.
3. **Penjelasan teori**: intuisi, rumus, dan alasan di balik setiap konsep, ditulis dalam Bahasa Indonesia.
4. **Eksperimen tambahan dan interpretasi output**: untuk membuktikan konsep secara empiris.
5. **Kesimpulan** di akhir bab.

> Tugas 2 (Enrichment) mata kuliah Deep Learning: *Code Reproduction + Theoretical Deep-Dive*.

---

## Daftar Isi

### Part 1: Foundations of Modern Transformer Models

| Bab | Notebook | Ringkasan | Colab |
|---|---|---|---|
| 1 | [The Need for Transformers](01_The_Need_for_Transformers.ipynb) | Mengapa RNN/LSTM tergantikan: pemrosesan sekuensial dan *context vector* tunggal vs. **attention** yang paralel. Notebook ini memvisualisasikan cross-attention penerjemahan EN→FR, multihead attention pada *"The movie was not bad"*, `pipeline` Hugging Face, *zero-shot learning*, dan skala parameter model. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/01_The_Need_for_Transformers.ipynb) |
| 2 | [A Deeper Look into Transformers](02_A_Deeper_Look_into_Transformers.ipynb) | Membedah arsitektur *Attention Is All You Need*: vanishing/exploding gradient (LSTM vs transformer), encoder/decoder layer, masking, **positional encoding** sinusoidal, **scaled dot-product attention** (mengapa dibagi √dₖ), **multihead attention**, dan FFN. Ditutup dengan mini-transformer yang dirakit dari nol dan dilatih untuk membalik urutan. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/02_A_Deeper_Look_into_Transformers.ipynb) |

### Part 2: Generative Transformers

| Bab | Notebook | Ringkasan | Colab |
|---|---|---|---|
| 3 | [Model Families and Architecture Variants](03_Model_Families_and_Architecture_Variants.ipynb) | Decoder-only (tokenizer **BPE GPT-2** dari nol, causal mask, blok GPT-2, **KV cache**), encoder-only (BERT, **MLM**, contextual embeddings), **embedding model** (Qwen3-Embedding, FAISS), dan **Mixture of Experts** (top-k gating, GShard, load-balancing loss). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/03_Model_Families_and_Architecture_Variants.ipynb) |
| 4 | [Text Generation Strategies and Prompting Techniques](04_Text_Generation_Strategies_and_Prompting_Techniques.ipynb) | Decoding dan sampling: greedy, beam search, top-k, nucleus (top-p), dan temperature, masing-masing dalam implementasi manual maupun `generate()`, lengkap dengan perbandingan keragaman vs. log-prob. Teknik prompting: zero/few-shot, **CoT**, self-consistency, structured CoT (Pydantic), contrastive CoT, **CoVe**, **Tree-of-Thoughts** (BFS Game of 24), dan **ThoT**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/04_Text_Generation_Strategies_and_Prompting_Techniques.ipynb) |
| 5 | [Preference Alignment and RAG](05_Preference_Alignment_and_RAG.ipynb) | MDP & Q-learning, **PPO** (RLHF pada GPT-2 dengan reward function buku), **DPO** (SFT dengan LoRA lalu DPO menggunakan TRL), **GRPO** (dari nol + `GRPOTrainer`), MixEval, dan **RAG** dari nol (chunking, embedding, FAISS, reranker cross-encoder, contextual compression, generator). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/05_Preference_Alignment_and_RAG.ipynb) |

### Part 3: Specialized Models

| Bab | Notebook | Ringkasan | Colab |
|---|---|---|---|
| 6 | [Multimodal Models](06_Multimodal_Models.ipynb) | Converter vs. perceiver, **Vision Transformer** (patching, [CLS], attention rollout), **CLIP**, analisis gambar dengan MLLM (SmolVLM), tokenisasi video (tubelet vs. frame), audio (**mel spectrogram**, AST, Whisper), dan **multimodal RAG** atas PDF Qwen3 (CLIP, FAISS, Table Transformer, VLM). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/06_Multimodal_Models.ipynb) |
| 7 | [Efficient and Specialized Small Language Models](07_Efficient_and_Specialized_SLMs.ipynb) | SLM sebagai router/filter/verifier; confusion matrix, precision/recall/F1; fine-tuning **ModernBERT** pada Financial PhraseBank (stratified split + undersampling); SFT SLM untuk nada **prososial** (perplexity) dan **terjemahan EN→ES** (OPUS-100); guard model. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/07_Efficient_and_Specialized_SLMs.ipynb) |
| 8 | [Training and Evaluating LLMs](08_Training_and_Evaluating_LLMs.ipynb) | Hyperparameter & gradient descent, **HPO** dengan successive halving (inti ASHA) pada SuperGLUE CB, experiment tracking, early stopping, **LoRA** dan **DoRA** (dari nol + PEFT), quantization (absmax, block-wise, FP16/BF16, int8 dinamis), **QLoRA** (NF4, double quantization), QA-LoRA, dan LQ-LoRA. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/08_Training_and_Evaluating_LLMs.ipynb) |
| 9 | [Optimizing and Scaling LLMs](09_Optimizing_and_Scaling_LLMs.ipynb) | Pruning (unstructured & structured head pruning), **knowledge distillation**, sharding (ZeRO, tensor parallel, `accelerate`), KV cache dan **paged attention**, layout memori & tiling GPU, **FlashAttention** (online softmax), Hadamard transform, **RoPE**, PI, YaRN, iRoPE, dan *needle in a haystack*. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/09_Optimizing_and_Scaling_LLMs.ipynb) |
| 10 | [Ethical and Responsible LLMs](10_Ethical_and_Responsible_LLMs.ipynb) | Bias data pretraining, deteksi toksisitas, probe bias kontrafaktual, **Captum** `LLMAttribution`, **LIME**, disclaimer, penalisasi token, FMTI, scanner ala **LLM Guard**, prompt injection guard, dan taksonomi **Llama Guard 4**. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yogahelmi/Transformers-in-Action/blob/main/10_Ethical_and_Responsible_LLMs.ipynb) |

---

## Gambaran Umum Isi Buku

**Part 1** membangun fondasi. Bab 1 menjelaskan *mengapa* transformer muncul, yaitu keterbatasan RNN dalam paralelisme dan dependensi jarak jauh. Bab 2 menjelaskan *bagaimana* transformer bekerja hingga ke level persamaan: attention $\text{softmax}(QK^\top/\sqrt{d_k})V$, multihead, positional encoding, residual + LayerNorm, dan FFN.

**Part 2** membahas model generatif modern. Bab 3 memetakan keluarga arsitektur (decoder-only, encoder-only, embedding, MoE) beserta kegunaannya. Bab 4 menunjukkan bahwa kualitas output bergantung pada *cara* memilih token (decoding/sampling) dan *apa* yang diminta (prompting). Bab 5 menyelaraskan model dengan preferensi manusia melalui perubahan bobot (RLHF/PPO, DPO, GRPO) serta dengan pengetahuan eksternal tanpa mengubah bobot (RAG).

**Part 3** membahas spesialisasi dan produksi. Bab 6 memperluas transformer ke gambar, video, dan audio. Bab 7 menunjukkan bahwa model kecil yang terspesialisasi sering lebih tepat guna. Bab 8 dan 9 membahas efisiensi training (HPO, PEFT, quantization) dan deployment (pruning, distillation, sharding, KV cache, FlashAttention, long context). Bab 10 menutup dengan bias, explainability, dan pengamanan LLM.

---

## Catatan Reproduksi

- **Bab 1–3** dieksekusi secara lokal di CPU. **Bab 4–10** dirancang dan dieksekusi di **Google Colab (GPU T4 gratis)**. Sel instalasi di awal notebook otomatis memasang versi library yang sama dengan yang dipakai saat pengujian (`transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`, `datasets 5.2.0`).
- Sel yang membutuhkan **API berbayar, model gated, atau GPU besar** (mis. Llama 3/4, Gemma 3, Mistral-7B 4-bit, GPT-4/GPT-4o, Qwen2.5-Omni-7B, vLLM, Ray, W&B, LLM Guard) tetap disertakan **persis seperti di buku**. Sel tersebut diawali `%%script echo ...` sehingga dilewati saat *Run all*. Hapus baris pertama itu untuk menjalankannya (setelah menyiapkan API key/akses yang diperlukan).
- Setiap konsep pada sel tersebut **direproduksi ulang** dengan model kecil yang terbuka (Qwen2.5-0.5B-Instruct, SmolLM2-135M, GPT-2, DistilBERT, BERT-mini, ModernBERT, SmolVLM-256M, Whisper-tiny, dll.) atau diimplementasikan dari nol di PyTorch, sehingga hasilnya terlihat sebagai output nyata.
- Jumlah data dan langkah training (SFT, DPO, GRPO) lebih kecil daripada di buku. Hasil kuantitatif karenanya berbeda, tetapi **alur dan polanya sama**.
- Beberapa listing buku mengandung salah cetak, bug, atau API yang sudah usang (mis. `RELU(...)` dan `self.d_v` di Bab 2, `Owen/Owen3-Embedding` di Bab 3, pipeline `translation` yang dihapus di transformers 5, dan penalisasi token di Bab 10). Perbaikannya dijelaskan di sel terkait.
- Penyesuaian untuk transformers v5 dan GPU T4 antara lain: training dengan FP32 (`bf16=False`, karena T4 tidak mendukung bf16 secara native), `warmup_steps` pecahan menggantikan `warmup_ratio`, nama dataset ber-*namespace* (`aps/super_glue`, `nyu-mll/glue`), dan `tokenizer(...)` menggantikan `encode_plus`.
- Setiap interpretasi ditulis berdasarkan **output aktual** run Colab, termasuk hasil yang tidak sesuai harapan (mis. halusinasi VLM kecil di Bab 6, LoRA yang kalah dari full fine-tuning pada model kecil di Bab 8, dan masalah *cold start* GRPO di Bab 5 beserta solusinya).

## Cara Menjalankan

**Google Colab (disarankan):** klik tombol *Open in Colab* pada tabel di atas → *Runtime → Change runtime type → T4 GPU* → *Runtime → Run all*.

**Lokal:**

```bash
git clone https://github.com/yogahelmi/Transformers-in-Action.git
cd Transformers-in-Action
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Struktur Repositori

```
Transformers-in-Action/
├── 01_The_Need_for_Transformers.ipynb
├── 02_A_Deeper_Look_into_Transformers.ipynb
├── 03_Model_Families_and_Architecture_Variants.ipynb
├── 04_Text_Generation_Strategies_and_Prompting_Techniques.ipynb
├── 05_Preference_Alignment_and_RAG.ipynb
├── 06_Multimodal_Models.ipynb
├── 07_Efficient_and_Specialized_SLMs.ipynb
├── 08_Training_and_Evaluating_LLMs.ipynb
├── 09_Optimizing_and_Scaling_LLMs.ipynb
├── 10_Ethical_and_Responsible_LLMs.ipynb
├── requirements.txt
└── README.md
```

## Referensi

- Koenigstein, N. (2025). *Transformers in Action*. Manning Publications.
- Vaswani, A. et al. (2017). *Attention Is All You Need*.
- Kode pendamping resmi buku: https://github.com/Nicolepcx/transformers-and-LLMs-in-action
