# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片清单：按 family 一族一片，这里把全部分片收拢成三张表。

分片规则见 scripts/gen_python_contract.py 的模块文档：
  * 切片单位 = 注册表声明的 family；未声明 family 的历史条目归入 `unassigned` 片。
  * 模块名 = family 名按固定规则规范化，规范化后互不冲突。
  * 片内条目带来源输出中的原始序号；下面按序号归并，
    因此键顺序 == `atlas schema --list` / `atlas schema --versions` 的输出顺序。
"""
from __future__ import annotations

from . import access_level as _access_level
from . import actsparsity as _actsparsity
from . import adcost as _adcost
from . import aderr as _aderr
from . import alignment_state as _alignment_state
from . import allocator as _allocator
from . import amortized as _amortized
from . import analysis as _analysis
from . import appcount as _appcount
from . import approxratio as _approxratio
from . import assembly_contract as _assembly_contract
from . import attention as _attention
from . import attribution as _attribution
from . import backend as _backend
from . import bayes as _bayes
from . import behavior_contract as _behavior_contract
from . import bisim as _bisim
from . import budget as _budget
from . import cacheio as _cacheio
from . import capability as _capability
from . import capability_ledger as _capability_ledger
from . import capcurve as _capcurve
from . import causal as _causal
from . import causal_effect as _causal_effect
from . import circuit as _circuit
from . import composition as _composition
from . import compute as _compute
from . import context_task as _context_task
from . import core as _core
from . import cost as _cost
from . import covshrink as _covshrink
from . import csbound as _csbound
from . import csrec as _csrec
from . import depthsep as _depthsep
from . import difftest as _difftest
from . import distill as _distill
from . import dp as _dp
from . import eig as _eig
from . import envelope as _envelope
from . import equivalence as _equivalence
from . import errorbudget as _errorbudget
from . import experiment as _experiment
from . import explore as _explore
from . import extrap as _extrap
from . import fem as _fem
from . import fft as _fft
from . import fftcount as _fftcount
from . import flow as _flow
from . import fmm as _fmm
from . import format as _format
from . import foundry as _foundry
from . import game as _game
from . import gnn as _gnn
from . import handcalc as _handcalc
from . import init as _init
from . import input_attribution as _input_attribution
from . import inquiry as _inquiry
from . import invreg as _invreg
from . import iterconv as _iterconv
from . import jacspec as _jacspec
from . import krylov as _krylov
from . import labelnoise as _labelnoise
from . import layerwise_prediction as _layerwise_prediction
from . import learning as _learning
from . import ledger as _ledger
from . import lipschitz as _lipschitz
from . import lll as _lll
from . import localrad as _localrad
from . import lowrank as _lowrank
from . import lpcomplex as _lpcomplex
from . import matconc as _matconc
from . import matfun as _matfun
from . import mg as _mg
from . import mi as _mi
from . import mixing as _mixing
from . import mixprec as _mixprec
from . import mmcomplex as _mmcomplex
from . import modelcheck as _modelcheck
from . import moe as _moe
from . import netflow as _netflow
from . import normdyn as _normdyn
from . import ntk as _ntk
from . import numeric as _numeric
from . import nystrom as _nystrom
from . import observe as _observe
from . import odestab as _odestab
from . import online as _online
from . import onlinesoftmax as _onlinesoftmax
from . import optimizer as _optimizer
from . import optlegit as _optlegit
from . import oracle as _oracle
from . import order as _order
from . import parallel as _parallel
from . import pdestab as _pdestab
from . import posenc as _posenc
from . import predictive_uncertainty as _predictive_uncertainty
from . import prescribe as _prescribe
from . import process as _process
from . import progver as _progver
from . import proposition as _proposition
from . import provenance as _provenance
from . import qmc as _qmc
from . import qtrain as _qtrain
from . import quad as _quad
from . import query as _query
from . import race as _race
from . import randnla as _randnla
from . import recursion as _recursion
from . import regret as _regret
from . import representation_geometry as _representation_geometry
from . import repro as _repro
from . import revision as _revision
from . import rewrite as _rewrite
from . import rff as _rff
from . import rlsample as _rlsample
from . import role as _role
from . import routestat as _routestat
from . import rwalk as _rwalk
from . import sde as _sde
from . import selfmeasure as _selfmeasure
from . import semantic as _semantic
from . import session as _session
from . import sketch as _sketch
from . import space as _space
from . import sparse_features as _sparse_features
from . import sparseatt as _sparseatt
from . import sparsefill as _sparsefill
from . import specdecode as _specdecode
from . import specimens as _specimens
from . import spectral as _spectral
from . import spectrum as _spectrum
from . import ssa as _ssa
from . import ssm as _ssm
from . import stationary as _stationary
from . import streaming as _streaming
from . import structure as _structure
from . import sufficiency as _sufficiency
from . import symexec as _symexec
from . import synth as _synth
from . import task as _task
from . import tensorid as _tensorid
from . import tensorrank as _tensorrank
from . import tokens as _tokens
from . import train as _train
from . import training_dynamics as _training_dynamics
from . import typesys as _typesys
from . import unassigned as _unassigned
from . import uncertainty as _uncertainty
from . import uq as _uq
from . import verified as _verified
from . import web as _web
from . import weights as _weights
from . import witness as _witness

#: 全部分片（按模块名排序；这个顺序不决定表的键顺序）。
_SHARDS = (
    _access_level,
    _actsparsity,
    _adcost,
    _aderr,
    _alignment_state,
    _allocator,
    _amortized,
    _analysis,
    _appcount,
    _approxratio,
    _assembly_contract,
    _attention,
    _attribution,
    _backend,
    _bayes,
    _behavior_contract,
    _bisim,
    _budget,
    _cacheio,
    _capability,
    _capability_ledger,
    _capcurve,
    _causal,
    _causal_effect,
    _circuit,
    _composition,
    _compute,
    _context_task,
    _core,
    _cost,
    _covshrink,
    _csbound,
    _csrec,
    _depthsep,
    _difftest,
    _distill,
    _dp,
    _eig,
    _envelope,
    _equivalence,
    _errorbudget,
    _experiment,
    _explore,
    _extrap,
    _fem,
    _fft,
    _fftcount,
    _flow,
    _fmm,
    _format,
    _foundry,
    _game,
    _gnn,
    _handcalc,
    _init,
    _input_attribution,
    _inquiry,
    _invreg,
    _iterconv,
    _jacspec,
    _krylov,
    _labelnoise,
    _layerwise_prediction,
    _learning,
    _ledger,
    _lipschitz,
    _lll,
    _localrad,
    _lowrank,
    _lpcomplex,
    _matconc,
    _matfun,
    _mg,
    _mi,
    _mixing,
    _mixprec,
    _mmcomplex,
    _modelcheck,
    _moe,
    _netflow,
    _normdyn,
    _ntk,
    _numeric,
    _nystrom,
    _observe,
    _odestab,
    _online,
    _onlinesoftmax,
    _optimizer,
    _optlegit,
    _oracle,
    _order,
    _parallel,
    _pdestab,
    _posenc,
    _predictive_uncertainty,
    _prescribe,
    _process,
    _progver,
    _proposition,
    _provenance,
    _qmc,
    _qtrain,
    _quad,
    _query,
    _race,
    _randnla,
    _recursion,
    _regret,
    _representation_geometry,
    _repro,
    _revision,
    _rewrite,
    _rff,
    _rlsample,
    _role,
    _routestat,
    _rwalk,
    _sde,
    _selfmeasure,
    _semantic,
    _session,
    _sketch,
    _space,
    _sparse_features,
    _sparseatt,
    _sparsefill,
    _specdecode,
    _specimens,
    _spectral,
    _spectrum,
    _ssa,
    _ssm,
    _stationary,
    _streaming,
    _structure,
    _sufficiency,
    _symexec,
    _synth,
    _task,
    _tensorid,
    _tensorrank,
    _tokens,
    _train,
    _training_dynamics,
    _typesys,
    _unassigned,
    _uncertainty,
    _uq,
    _verified,
    _web,
    _weights,
    _witness,
)

#: SCHEMA_IDS 的全部条目，按来源输出中的序号排序。
SCHEMA_IDS_ENTRIES = tuple(sorted(
    (entry for shard in _SHARDS for entry in shard.SCHEMA_IDS_ENTRIES),
    key=lambda entry: entry[0],
))

#: ARTIFACT_IDS 的全部条目，按来源输出中的序号排序。
ARTIFACT_IDS_ENTRIES = tuple(sorted(
    (entry for shard in _SHARDS for entry in shard.ARTIFACT_IDS_ENTRIES),
    key=lambda entry: entry[0],
))

#: ARTIFACT_ID_STATES 的全部条目，按来源输出中的序号排序。
ARTIFACT_ID_STATES_ENTRIES = tuple(sorted(
    (entry for shard in _SHARDS for entry in shard.ARTIFACT_ID_STATES_ENTRIES),
    key=lambda entry: entry[0],
))
