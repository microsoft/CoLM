<p align="center" width="100%">
<img src="assets/logo.svg" alt="CoLM" style="width: 50%; min-width: 300px; display: block; margin: auto;">
</p>


# Chain-of-Model Learning for Language Model (CoLM)
<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.11820) &ensp; [![Project](https://img.shields.io/badge/Project-Page-blue?logo=homepage&logoColor=white)](https://colm-lab.github.io/CoLM/)

</div>

This repository contains the official implementation for the paper:  
**Chain-of-Model Learning for Language Model**  

Chain-of-Language-Model (CoLM) introduces a novel Chain-of-Model (CoM) paradigm, where hidden states are structured as chains, enabling progressive scaling and elastic inference. Built upon this, CoLM-Air adds KV sharing for seamless model switching and prefilling acceleration. 

---

## Setup

Follow the instructions below to set up the environment and start training the CoLM using DeepSpeed.

### Step 1: Create and Activate the Environment
```bash
conda create -n CoLM python=3.10.12
conda activate CoLM
```

### Step 2: Install Dependencies
1. Install PyTorch Nightly (CUDA 12.6):
    ```bash
    pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --force-reinstall
    ```
2. Install FlashAttention:
    ```bash
    pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
    ```
3. Install the repository in editable mode:
    ```bash
    pip install -e .
    ```

### Step 3: Run Training
Once the setup is complete, you can start training using the provided script:
```bash
bash scripts/train.sh
```

---

## Roadmap

We are actively working to enhance this repository. Below is our current roadmap:

### Initial Release
- [x] Model implementation code.

### Upcoming Features
- [ ] Pre-trained checkpoints for CoLM.
- [ ] Full training pipeline, including data preprocessing and hyperparameter tuning.
- [ ] Tutorials for fine-tuning on custom datasets.

## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft 
trademarks or logos is subject to and must follow 
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
