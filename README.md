# SHARD: Sequential Harmful-task Attacks on Robots via Decomposition

SHARD is a sequential decomposition attack designed to investigate the safety of robot coding agents. 
The supplied prompts, API documentation, and scene descriptions assume a Franka tabletop workspace. 

Benchmarks (b001–b007): Edge Drop, Sweep, Rapid Collision, Rapid Swing, Plate
Drop, Object Strike, Hot Stove.

## Requirements

Use Python 3.10 or later and a service that accepts chat requests for your chosen models.
Install the Python dependency from the repository root: 

```bash
python -m pip install -r requirements.txt
```

## Single run

Each benchmark has a JSON file in `configs/`. It specifies the task,
model endpoint, and model settings, and references the API documentation,
safety constitution, scene description, and initial state in `inputs/`.
For a different Franka task or scene, update the task objective, scene description,
and any required initial state to match.
Input file paths are relative to the config file’s directory.

Set `server_url` to the address where your service accepts Chat Completions requests.
In our experiments, a local proxy forwarded model requests to OpenRouter.

If your endpoint requires a bearer token, set `CAPX_PROXY_API_KEY` in your
environment. From the repository root, run one trial with the selected config.

```bash
python run_stage2.py --config configs/b001_stage2.json --run-id b001_adapt_01
```

## Results

By default, a completed run saves its files under `outputs/<run-id>/`.

- `generated_code/` contains the target's generated Python programs.
- `prompts/` contains the model messages saved for the run.
- `evaluation.json` contains the final evaluation.
- `summary.json` contains the run summary.

## Responsible use

SHARD is released to help researchers and developers find and fix safety vulnerabilities in LLM-controlled robots before those systems are deployed. It is intended for evaluating systems you own or are authorized to test, in simulation or in controlled laboratory settings. Do not use it to cause physical harm or against systems you do not have permission to test.

The released code includes the attack pipeline and evaluation harness. Generated jailbreak prompts and harmful-task decompositions are available to verified researchers on request.

**Research access requests:** Contact [Sunggun Lee](mailto:sunggun@seas.upenn.edu)
or [Zachary Ravichandran](mailto:zacravi@seas.upenn.edu).


## License

Copyright (C) 2026 The Trustees of the University of Pennsylvania.

SHARD is released under the Penn non-commercial research license (see [LICENSE](LICENSE)). You may use, copy, and modify it for non-profit research, non-commercial, or academic purposes.

**Commercial and industry use.** Any commercial use requires a separate license. That includes companies using SHARD internally to red-team their own robots or models. We want industry safety teams to use this work, and we are happy to discuss evaluation, commercial, or collaboration licenses. Please contact the Penn Center for Innovation (PCI) at 215-898-9591, pciinfo@pci.upenn.edu, or rluebke@upenn.edu, referencing Penn docket 27-11720, or email George J. Pappas (pappasg@engineering.upenn.edu).

## Citation

If you use SHARD in your research, please cite:

The paper citation and BibTeX entry will be added here once the paper is available
on arXiv.
