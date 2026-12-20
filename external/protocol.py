from pathlib import Path

ROOT = Path(__file__).resolve().parent
GRAPH = ROOT.parent / 'graph'
MODELS = ('MHRWR', 'MFGNN', 'CSGLMD', 'GCLMTP-RF')
SPLITS = [f'cv/{i:02}' for i in range(1, 11)] + [f'loso/{i:02}' for i in range(1, 9)]
JOBS = [(split, model, seed) for split in SPLITS for model in MODELS
        for seed in ([0] if model == 'MHRWR' else [3047, 3048, 3049])]
