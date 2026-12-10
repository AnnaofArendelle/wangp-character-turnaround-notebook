# WanGP Universal Character Turnaround Notebook

A configurable **Colab / Kaggle notebook** for generating multiple character turnaround-sheet candidates through WanGP's headless Python backend.

## Open / download

- [Notebook](./WanGP_Universal_Character_Turnaround.ipynb)
- [Kaggle notebook](https://www.kaggle.com/code/kexinan2/wangp-universal-character-turnaround)
- [Runner source](./wangp_turnaround.py)
- [Example configuration](./config.example.json)
- [Offline tests](./test_portable_notebook.py)
- [Validation scope](./VALIDATION.json)

This repository and the Kaggle notebook are initially **private**. Reference photographs, generated pictures, credentials, model weights and the image-containing local bundle are **not uploaded**. The example image paths are placeholders: supply your own pictures or attach an authorized Dataset.

## Features

- Multiple characters and multiple seed candidates in one sequential WanGP process.
- Hugging Face checkpoint repo/file/revision settings, with separate encoder and adapter sources.
- Compatible local/HF caches, persistent HF-cache option, and isolated writable model views.
- Editable prompts, costume/hairstyle locks, reference crops, native output resolution, steps, guidance, adapter strength and resource limits.
- Reference previews and explicit confirmation bound to the actual prepared image hashes.
- Live logs, bounded subprocess execution, partial-result recovery and original-PNG exports.
- All installation/inference switches are off by default; opening or default Run All does not launch inference.

## Model compatibility

The bundled adapters are **Krea2 Turbo Identity Edit v2** (default 8 steps, guidance 0) and **Krea2 RAW Identity Edit v1.2** (default 20 steps, guidance 2). Both accept up to **two reference images**. Custom checkpoints and LoRAs must match the selected WanGP architecture; this is not an arbitrary-Hugging-Face-model loader. Extra references are rejected, not silently discarded.

Identity editing is not exact clothing reconstruction or geometric 3D reconstruction. A face crop is not an independent side-view reference. Use consistent costume/hair references and describe neckline, shoulder coverage, sleeves, straps, hair parting, braids and length placement explicitly. Generated front/profile/back layout and identity still require visual inspection. Increasing resolution or Turbo steps is not a fidelity guarantee.

## Quick start

1. Download the Notebook and open it in Colab, or open the private Kaggle link while logged in to the owner account.
2. Select an appropriate GPU runtime. Kaggle needs Internet enabled and your reference inputs attached. Private GitHub repositories may require GitHub authorization in Colab; uploading the downloaded Notebook also works.
3. Configure `CHARACTERS` with unique IDs, real reference paths, prompts and locked details. Copy a character dictionary to add more characters.
4. Start with one character at 1344×768. Set `PREPARE_INPUTS=True`, run the preview cell, inspect all reference crops, then set `CONFIRM_REFERENCES=True` and run confirmation.
5. Choose compatible HF/local sources and cache paths. Keep environments/model views on local writable storage; Drive/FUSE may not support their symlinks. `HF_CACHE_ROOT` can store persistent HF files, but streaming large weights from Drive can be slow.
6. Enable `RUN_GENERATION`. The bounded run includes required setup/model download/inference. Optional preinstallation has a separate explicit setup budget.
7. Inspect the generated candidates and enable export. Default 2K means a **2560×1440 whole sheet**, not a 2K-wide individual view.

The notebook does not allocate cloud resources via API. Other GPU types and low-RAM Colab runtimes require explicit experimental opt-in; sufficient resources and compatibility are not guaranteed.

## Validation and provenance

Pinned WanGP source: `f1fcb1e169d86abfcefe6aeb72cd670c25090456`. The underlying Krea2/T4 recipe has run successfully on Kaggle, but prior character-sheet outputs had fidelity limitations. **The new notebook changes have been tested offline, not re-run end-to-end on GPU or Colab.**

29 CPU/mock tests cover configuration, reference preparation, source/cache integrity, model definitions, safe default notebook replay, native-output checks, failure recovery and process-group timeouts. Notebook schema and code-cell compilation also passed.

Run the offline tests from this repository:

```bash
python3 -m unittest -v test_portable_notebook
```

No GPU job is started by publishing this repository or saving its Kaggle copy. WanGP and downloaded models remain subject to their respective upstream licenses and terms.
