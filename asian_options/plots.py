"""Figures read the saved CSVs so simulation and presentation remain separate."""
import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'asian-options-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with open(path,newline='') as file:
        return list(csv.DictReader(file))


def column(rows,name):
    return np.array([float(row[name]) for row in rows])


def save(fig,directory,name):
    for ax in fig.axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(directory/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(directory/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)


def gap_panel(ax,rows,label=None,zoom=False):
    x=column(rows,'strike')
    ax.plot(x,column(rows,'gap'),label=label)
    ax.fill_between(x,column(rows,'gap_low90'),column(rows,'gap_high90'),alpha=.18)
    ax.axhline(0,color='black',lw=.7)
    ax.set(xlabel='Strike K',ylabel='Geometric-control MC − TW')
    if zoom:ax.set_xlim(.8,1.2)


def make_figures(output):
    output=Path(output)
    directory=output/'figures';directory.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    paths=read(output/'q5_paths.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i in (1,2,3):
        axes[0].plot(column(paths,'time'),column(paths,'brownian_'+str(i)))
        axes[1].plot(column(paths,'time'),column(paths,'spot_'+str(i)))
    axes[0].set(xlabel='Time (years)',ylabel='W(t)',title='Brownian paths: uniform draws + Box–Muller')
    axes[1].set(xlabel='Time (years)',ylabel='S(t)',title='Exact geometric Brownian motion')
    save(fig,directory,'q5_paths')
    rows=read(output/'q8_convergence.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,method in zip(axes,('plain','geometric')):
        group=[r for r in rows if r['method']==method]
        x=column(group,'paths')
        ax.plot(x,column(group,'price'),marker='o',label=method+' MC')
        ax.fill_between(x,column(group,'ci_low'),column(group,'ci_high'),alpha=.2,label='Pointwise 90% CI')
        ax.axhline(float(group[0]['tw']),color='#ac4e2a',ls='--',label='Discrete TW')
        ax.set(xscale='log',xlabel='Main-sample paths',ylabel='Call price',title=method.capitalize())
        ax.legend(fontsize=8)
    save(fig,directory,'q8_convergence')
    rows=read(output/'q9_strike.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    x=column(rows,'strike');y=column(rows,'geometric');h=column(rows,'geometric_halfwidth90')
    axes[0].plot(x,y,label='Geometric-control MC');axes[0].fill_between(x,y-h,y+h,alpha=.2)
    axes[0].plot(x,column(rows,'tw'),ls='--',label='TW');axes[0].legend()
    axes[0].set(xlabel='Strike K',ylabel='Call price')
    gap_panel(axes[1],rows);gap_panel(axes[2],rows,zoom=True)
    save(fig,directory,'q9_strike')
    rows=read(output/'q10_volatility.csv');x=column(rows,'volatility')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    y=column(rows,'geometric');h=column(rows,'geometric_halfwidth90')
    axes[0].plot(x,y,label='Geometric-control MC');axes[0].fill_between(x,y-h,y+h,alpha=.2)
    axes[0].plot(x,column(rows,'tw'),ls='--',label='TW');axes[0].legend()
    axes[0].set(xlabel='Annual volatility σ',ylabel='Call price')
    axes[1].plot(x,column(rows,'gap'));axes[1].fill_between(x,column(rows,'gap_low90'),column(rows,'gap_high90'),alpha=.2)
    axes[1].axhline(0,color='black',lw=.7);axes[1].set(xlabel='Annual volatility σ',ylabel='MC − TW')
    save(fig,directory,'q10_volatility')
    rows=read(output/'q11_fixings.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for label in ('continuous','daily','weekly','monthly'):
        group=[r for r in rows if r['grid']==label]
        for ax in axes:ax.plot(column(group,'strike'),column(group,'tw'),label=label)
    for ax in axes:ax.set(xlabel='Strike K',ylabel='TW call price');ax.legend()
    axes[1].set_xlim(.8,1.2)
    save(fig,directory,'q11_fixings')
    rows=read(output/'q12_gaps.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for count in (126,26,6):
        group=[r for r in rows if int(r['fixings'])==count]
        gap_panel(axes[0],group,label=str(count)+' fixings');gap_panel(axes[1],group,label=str(count)+' fixings',zoom=True)
    for ax in axes:ax.legend(fontsize=8)
    save(fig,directory,'q12_gaps')
    rows=read(output/'q13_timing.csv')
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(rows))
    ax.bar(x-.18,column(rows,'mc_seconds'),.36,label='Geometric-control MC (pilot included)')
    ax.bar(x+.18,column(rows,'tw_seconds'),.36,label='Discrete TW')
    ax.set(xticks=x,xticklabels=[r['fixings']+' fixings' for r in rows],yscale='log',ylabel='Median wall time per price (seconds)')
    ax.legend(fontsize=8);save(fig,directory,'q13_timing')
    rows=read(output/'q16_controls.csv');x=column(rows,'strike')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name in ('plain','geometric','via_parity','parity_switch','mean','combined'):
        h=column(rows,name+'_halfwidth90')
        for ax in axes:ax.plot(x,np.maximum(h,1e-18),label=name)
    for ax in axes:ax.set(yscale='log',xlabel='Strike K',ylabel='90% CI halfwidth (floor 1e−18)');ax.legend(fontsize=8)
    axes[1].set_xlim(.8,1.2)
    save(fig,directory,'q16_controls')
