import argparse
import json

from .monte_carlo import price_mc
from .pricing import tw_price


def main():
    parser=argparse.ArgumentParser(description='Arithmetic Asian options: TW and uniform-only Monte Carlo.')
    commands=parser.add_subparsers(dest='command',required=True)
    price=commands.add_parser('price')
    price.add_argument('--strike',type=float,default=1.)
    price.add_argument('--spot',type=float,default=1.)
    price.add_argument('--rate',type=float,default=.01)
    price.add_argument('--volatility',type=float,default=.3)
    price.add_argument('--maturity',type=float,default=.5)
    price.add_argument('--fixings',type=int,default=126)
    price.add_argument('--kind',choices=('call','put'),default='call')
    price.add_argument('--paths',type=int,default=200000)
    price.add_argument('--pilot-paths',type=int,default=10000)
    price.add_argument('--seed',type=int,default=42)
    study=commands.add_parser('study')
    study.add_argument('--quick',action='store_true')
    study.add_argument('--output',default='results/full')
    study.add_argument('--paths',type=int)
    study.add_argument('--pilot-paths',type=int)
    args=parser.parse_args()
    try:
        if args.command=='study':
            from .study import run_study
            run_study(args.output,args.quick,args.paths,args.pilot_paths)
        else:
            parameters={name:getattr(args,name) for name in ('spot','rate','volatility','maturity','fixings','kind')}
            estimates=price_mc(args.strike,paths=args.paths,pilot_paths=args.pilot_paths,seed=args.seed,**parameters)
            output=dict(tw=tw_price(args.strike,**parameters),
                        estimates={name:value.to_dict() for name,value in estimates.items()})
            print(json.dumps(output,indent=2,allow_nan=False))
    except ValueError as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
