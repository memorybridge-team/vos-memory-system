from pathlib import Path
p = Path("unseen_eval.py"); s = p.read_text()
def sub(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)
sub("""        elif dataset == 'pumavos':
            base = DATA / 'PUMaVOS/extracted/PUBLIC_PUMaVOS'
            self.ignore = None
""", """        elif dataset == 'pumavos':
            base = DATA / 'PUMaVOS/extracted/PUBLIC_PUMaVOS'
            self.ignore = None
        elif dataset == 'vost':
            base = VOST
            self.ignore = 255
""")
sub("CHECKPOINTS = Path('/workspace/j700qtcgrg/CMMT/checkpoints')\n",
    "CHECKPOINTS = Path('/workspace/j700qtcgrg/CMMT/checkpoints')\nVOST = Path('/workspace/j700qtcgrg/datasets/VOST/extracted/VOST')\n")
sub("""    else:
        names = sorted(p.name for p in (DATA / 'PUMaVOS/extracted/PUBLIC_PUMaVOS/JPEGImages').iterdir() if p.is_dir())
""", """    elif args.dataset == 'vost':
        names = [x.strip() for x in (VOST / 'ImageSets/val.txt').read_text().splitlines() if x.strip()]
    else:
        names = sorted(p.name for p in (DATA / 'PUMaVOS/extracted/PUBLIC_PUMaVOS/JPEGImages').iterdir() if p.is_dir())
""")
p.write_text(s)
