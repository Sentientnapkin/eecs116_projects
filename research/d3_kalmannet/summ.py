import json,sys
for t in sys.argv[1:]:
    r=json.load(open(f'res/{t}.json')); print(t)
    for arm in ('chain_prod','eskf_fixed','eskf_fixed_ctl','eskf_gru'):
        if arm not in r: continue
        for hz in ('10s','20s','full'):
            print(' ',arm,hz,'meanerr R/F/W/all',[round(r[arm][hz][k]['mean_err'],3) for k in 'R F W all'.split()], ('m mean/within-std/across-std all %.2f %.2f %.2f; R/F/W m %s'%(r[arm][hz]['all']['m_mean'],r[arm][hz]['all']['m_std_within'],r[arm][hz]['all']['m_std_across'],[round(r[arm][hz][k]['m_mean'],2) for k in 'RFW'])) if arm=='eskf_gru' else '')
