"""Create an empty run without deleting or overwriting final evaluation evidence."""
import argparse
import re
import shutil
from .common import ROOT

def create(name):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',name):
        raise ValueError('Experiment names may contain only letters, digits, underscores, and hyphens.')
    target=ROOT/'experiments'/name
    target.mkdir(parents=True,exist_ok=False)
    for folder in ['src','web','tests']:
        shutil.copytree(ROOT/folder,target/folder,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ['requirements.txt','requirements.lock.txt','verify.py','start-app.cmd']:
        if (ROOT/file).exists():
            shutil.copy2(ROOT/file,target/file)
    (target/'docs').mkdir()
    (target/'.gitignore').write_text('.venv/\n.cache/\ndata/\n__pycache__/\n',encoding='utf-8')
    print('Created:',target)
    print('Use the original environment Python with this new working directory.')
    print('For a new experiment, pass --seed-offset 100000 (or a fresh larger offset) to generate, train-rl, and evaluate-driving.')
    print('For exact procedural seed reproduction, leave the offset at zero. Do not tune against previously inspected tests.')
    return target

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    create(parser.parse_args().name)
