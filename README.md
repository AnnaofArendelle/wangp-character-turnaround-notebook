# WanGP Universal Character Turnaround Notebook

A configurable **Colab / Kaggle notebook** for generating multiple character turnaround-sheet candidates through WanGP's headless Python backend.

## Open / download

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnnaofArendelle/wangp-character-turnaround-notebook/blob/main/WanGP_Universal_Character_Turnaround.ipynb)

The Colab button opens the public GitHub notebook directly; GitHub private-repository authorization is not required. Sign in to Google when Colab requests it, then use **File → Save a copy in Drive** if you want your own editable copy. Run the two initialization cells to display the form; no GPU inference starts until you click Generate.

- [Interactive form Notebook](./WanGP_Universal_Character_Turnaround.ipynb)
- [Advanced Colab forms / JSON Notebook](./WanGP_Advanced_Config.ipynb)
- [Form component source](./notebook_ui.py)
- [Kaggle notebook](https://www.kaggle.com/code/kexinan2/wangp-universal-character-turnaround)
- [Runner source](./wangp_turnaround.py)
- [Example configuration](./config.example.json)
- [Offline tests](./test_portable_notebook.py)
- [Validation scope](./VALIDATION.json)

This GitHub repository is **public**. The separate Kaggle notebook remains **private** and requires the owner's account. Reference photographs, generated pictures, credentials, model weights and the image-containing local bundle are **not uploaded**. The example image paths are placeholders: supply your own pictures or attach an authorized Dataset.

## Features

- Multiple characters and multiple seed candidates in one sequential WanGP process.
- Hugging Face checkpoint repo/file/revision settings, with separate encoder and adapter sources.
- Compatible local/HF caches, persistent HF-cache option, and isolated writable model views.
- Editable prompts, costume/hairstyle locks, reference crops, native output resolution, steps, guidance, adapter strength and resource limits.
- Reference previews and explicit confirmation bound to the actual prepared image hashes.
- Live logs, bounded subprocess execution, partial-result recovery and original-PNG exports.
- Widget-first inputs and buttons: add/remove roles, upload references, preview, confirm, generate, stop and export. No editing True/False is required.
- Initialization displays the form and may install a missing lightweight widget dependency; it does not load models or start inference.

## Model compatibility

The bundled adapters are **Krea2 Turbo Identity Edit v2** (default 8 steps, guidance 0) and **Krea2 RAW Identity Edit v1.2** (default 20 steps, guidance 2). Both accept up to **two reference images**. Custom checkpoints and LoRAs must match the selected WanGP architecture; this is not an arbitrary-Hugging-Face-model loader. Extra references are rejected, not silently discarded.

Identity editing is not exact clothing reconstruction or geometric 3D reconstruction. A face crop is not an independent side-view reference. Use consistent costume/hair references and describe neckline, shoulder coverage, sleeves, straps, hair parting, braids and length placement explicitly. Generated front/profile/back layout and identity still require visual inspection. Increasing resolution or Turbo steps is not a fidelity guarantee.

## Quick start

1. Download the Notebook and open it in Colab, or open the private Kaggle link while logged in to the owner account.
2. Select an appropriate GPU runtime. Kaggle needs Internet enabled and your reference inputs attached. The GitHub notebook is public, so the Colab entry does not need authorization to a private GitHub repository; Google sign-in is still needed to run or save your copy.
3. Run the two initialization cells to display the form. Fill model sources, prompts and parameters in the widgets; add/remove characters using buttons.
4. Upload or fill paths for 1–2 references per role. Click Preview, inspect the images/crops, then Confirm. A changed field invalidates confirmation.
5. Start with one role at 1344×768, then choose 2K after visual approval. Click Generate to launch the bounded backend job.
6. The background task keeps Stop responsive. Stop cancels later stages and terminates only owned subprocess groups, not the notebook kernel or other jobs. It **does not disconnect the cloud GPU runtime**; disconnect unused runtimes manually.
7. Inspect generated candidates and click Export/Download. Kaggle downloads are available through its output panel. Default 2K means the whole 2560×1440 sheet.

Keep environments/model views on local writable storage. The form supports JSON configuration import/export, rejects unsupported fields instead of dropping them, and provides separate optional encoder/adapter sources. For complex multi-adapter configuration or noninteger time budgets use the Advanced Notebook.

The notebook does not allocate cloud resources via API. Other GPU types and low-RAM Colab runtimes require explicit experimental opt-in; sufficient resources and compatibility are not guaranteed.

## Validation and provenance

Pinned WanGP source: `f1fcb1e169d86abfcefe6aeb72cd670c25090456`. The underlying Krea2/T4 recipe has run successfully on Kaggle, but prior character-sheet outputs had fidelity limitations. **The new notebook changes have been tested offline, not re-run end-to-end on GPU or Colab.**

47 CPU/mock/component tests cover configuration, reference preparation, source/cache integrity, model definitions, safe default notebook replay, native-output checks, failure recovery and process-group timeouts. Notebook schema and code-cell compilation also passed. Tests verify widget initialization, uploads, invalidation, configuration roundtrips, repeated clicks and owned-process cancellation. Real Colab/Kaggle browser interaction has not yet been end-to-end verified.

Run the offline tests from this repository:

```bash
python3 -m pip install "ipywidgets>=7.7,<9"
python3 -m unittest -v test_portable_notebook test_notebook_ui
```

No GPU job is started by publishing this repository or saving its Kaggle copy. WanGP and downloaded models remain subject to their respective upstream licenses and terms.
