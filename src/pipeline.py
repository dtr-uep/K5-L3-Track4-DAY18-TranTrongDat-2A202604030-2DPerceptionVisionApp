import argparse
from .common import ROOT

def main():
    parser=argparse.ArgumentParser(description='Semantic Drive reproducible pipeline')
    parser.add_argument('command',choices=['generate','train-vision','evaluate-test','train-rl','evaluate-driving','download-segmenter'])
    parser.add_argument('--episodes',type=int,default=40)
    parser.add_argument('--frames',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--timesteps',type=int,default=4096)
    parser.add_argument('--seed-offset',type=int,default=0,help='Use a new large offset (e.g. 100000) for genuinely fresh episode seeds.')
    parser.add_argument('--no-record',action='store_true',help='Disable episode recording (default records every trial).')
    args=parser.parse_args()
    if args.command=='generate':
        from .dataset import generate
        if (ROOT/'docs/test-metrics.json').exists():
            raise RuntimeError('Frozen test artifacts exist. Use a new experiment directory for a new dataset.')
        generate(args.episodes,args.frames,args.seed_offset)
    elif args.command=='train-vision':
        if (ROOT/'docs/test-metrics.json').exists():
            raise RuntimeError('Frozen test evaluated. Start a new experiment with a fresh holdout before retraining.')
        from .vision_training import train
        train(args.epochs)
    elif args.command=='evaluate-test':
        from .vision_training import test
        test()
    elif args.command=='train-rl':
        if (ROOT/'docs/driving-metrics.json').exists():
            raise RuntimeError('Driving test already evaluated. Start a new experiment before retraining.')
        from .driving import train_policy
        train_policy(args.timesteps,not args.no_record,args.seed_offset)
    elif args.command=='evaluate-driving':
        from .driving import evaluate_policies
        evaluate_policies(args.episodes,not args.no_record,args.seed_offset)
    elif args.command=='download-segmenter':
        from .reconstruction import load_segmenter,MODEL_ID
        load_segmenter(download=True)
        print('Cached:',MODEL_ID)

if __name__=='__main__':
    main()
