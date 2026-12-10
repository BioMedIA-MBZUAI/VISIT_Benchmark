"""Open models in the MIMIC results: run folder (encounters/<batch>/<folder>) -> label."""
NAME = {"qwen": "Qwen3.8 27B (thinking off)", "qwen_think": "Qwen3.8 27B (thinking on)",
        "gemma": "Gemma 4 31B (thinking off)", "gemma_think": "Gemma 4 31B (thinking on)",
        "nemotron": "Nemotron 3 Nano Omni 30B (budget 512)",
        "qwen9": "Qwen3.5 9B (thinking off)", "qwen9_think": "Qwen3.5 9B (thinking on)",
        "gemma12": "Gemma 4 12B (thinking off)", "gemma12_think": "Gemma 4 12B (thinking on)",
        "nemotron12": "Nemotron Nano 12B v2 VL (thinking off)",
        "nemotron12_think": "Nemotron Nano 12B v2 VL (thinking on)",
        "glm_think": "GLM-4.6V FP8 (budget 512)", "glm9_think": "GLM-4.6V-Flash 9B (budget 512)",
        "inkling_think": "Inkling 2 Mini (effort low)",
        "medgemma2_think": "MedGemma 2 26B-A4B (thinking on)"}
