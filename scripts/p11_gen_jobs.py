"""p11: write scripts/p11_all.jobs. Priority order: clean seeds 1,2,2024; clean seeds 3,4; paper protocol.
Skips tva cells that already exist (reused from p9/p10). Usage: python scripts/p11_gen_jobs.py"""
import os
S = '/DATA/rashmi_2521cs34/'
TD = S + 'GS_p11/teachers/'
def bt(m, s): return S + f'GS_p6/teachers/p6_base_clean_seed{s}.pk' if m == 'tva' else TD + f'p11_base_{m}_clean_seed{s}.pk'
def dt(m, s): return S + f'GS_p10_soma/teachers/p10_Dteach_seed{s}.pk' if m == 'tva' else TD + f'p11_Dteach_{m}_clean_seed{s}.pk'
A = '--branch_sd 1 --sd_tau 2'
B = '--depth_sd 0.3 --depth_ce 0.3'
C = '--rel_kd 1000'
KD = '--emo_kd 1.0 --emo_kd_tau 2'
def flags(i, m, s):
    return {'A': A, 'B': B, 'LA': '--logit_adj 1.0',
            'C': f'{C} --teacher_path {bt(m,s)}',
            'D': f'{KD} --teacher_path {dt(m,s)}',
            'F': f'{KD} --emo_kd_cw --teacher_path {bt(m,s)}',
            'AB': f'{A} {B}',
            'ABC': f'{A} {B} {C} --teacher_path {bt(m,s)}',
            'ABCD': f'{A} {B} {C} {KD} --teacher_path {dt(m,s)}',
            'ABCDF': f'{A} {B} {C} {KD} --emo_kd_cw --teacher_path {dt(m,s)}'}[i]
# tva cells that already exist locally: (id, protocol) -> (prefix, seeds)
EXIST = {('base','clean'):'p9_base_clean', ('base','paper'):'p9_base_paper', ('A','clean'):'p9_A_clean', ('A','paper'):'p9_A_paper',
 ('B','clean'):'p6_dsd03ce03_clean', ('B','paper'):'p6_dsd03ce03_paper', ('C','clean'):'p9_rel1000_clean', ('C','paper'):'p9_rel1000_paper',
 ('D','clean'):'p10_Dkd_clean', ('D','paper'):'p10_Dkd_paper', ('F','clean'):'p10_fkd10_clean', ('F','paper'):'p10_fkd10_paper',
 ('LA','clean'):'p9_la10_clean', ('LA','paper'):'p9_la10_paper', ('AB','clean'):'p10_AB_clean', ('ABC','clean'):'p10_ABC_clean'}
def have(i, m, prot, s):
    return m == 'tva' and (i, prot) in EXIST and os.path.exists(f'results/experiments/{EXIST[(i, prot)]}_seed{s}.json')
def job(i, m, prot, s):
    n = f'p11_{i}_{m}_{prot}_seed{s}'
    f = {'base': '', 'Dteach': '--win -1 -1'}.get(i) 
    if f is None: f = flags(i, m, s)
    f += f' --modals {m} --seed {s}'
    if prot == 'clean': f += ' --clean_valid --select_on valid'
    if prot == 'clean' and i == 'base': f += f' --dump_teacher {bt(m, s)}'
    if prot == 'clean' and i == 'Dteach': f += f' --dump_teacher {dt(m, s)}'
    return f'{n}|{f} --save_logits results/logits/{n}.npz'
out = []
def stage(prot, seeds):
    for s in seeds:  # teachers first
        if prot == 'clean':
            for m in ['va', 'ta', 'tv', 't']:
                out.append(job('base', m, prot, s)); out.append(job('Dteach', m, prot, s))
    for s in seeds:
        if prot == 'paper':
            for m in ['va', 'ta', 'tv', 't']: out.append(job('base', m, prot, s))
        for m in ['va', 'ta', 'tv']:
            for i in ['A', 'B', 'LA', 'C', 'D', 'F']: out.append(job(i, m, prot, s))
        for i in ['B', 'LA', 'C', 'D', 'F']: out.append(job(i, 't', prot, s))
        for m in ['tva', 'va', 'ta', 'tv']:
            for i in ['AB', 'ABC', 'ABCD', 'ABCDF']:
                if not have(i, m, prot, s): out.append(job(i, m, prot, s))
stage('clean', [1, 2, 2024]); stage('clean', [3, 4]); stage('paper', [1, 2, 2024, 3, 4])
open('scripts/p11_all.jobs', 'w', newline='
').write('
'.join(out) + '
')
print(len(out), 'jobs')
