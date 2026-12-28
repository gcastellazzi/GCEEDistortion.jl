"""Markdown tables of docs/study/hexalab-impeller.md from the JSON results."""
import json,sys
imp=json.load(open(sys.argv[1])); anc=json.load(open(sys.argv[2])) if len(sys.argv)>2 else {}
out=[]
out.append("| source | field | E_I/‖u‖ orig → opt | E_h/‖u‖ orig → opt | ϑ3/E_I orig / opt | diag/E_I orig / opt | worst-200 share orig → opt |")
out.append("|---|---|---|---|---|---|---|")
for s in ('rim','axis'):
    for f in ('axial','radial','tangential','dilatation'):
        a=imp[f'orig|{s}|{f}']; b=imp[f'opt|{s}|{f}']
        out.append(f"| {s} | {f} | {a['EI_rel']:.4f} → {b['EI_rel']:.4f} | {a['Eh_rel']:.4f} → {b['Eh_rel']:.4f} | {a['theta_EI']:.4f} / {b['theta_EI']:.4f} | {a['diag_EI']:.3f} / {b['diag_EI']:.3f} | {100*a['worst200']:.0f}% → {100*b['worst200']:.0f}% |")
out.append("")
out.append("Ranking of the cells by error density E_I,K²/|K| (orig mesh; the opt mesh differs by at most 0.03):")
out.append("")
out.append("| source | field | Spearman 1−q_SJ | 1−q_ICN | χ_K | ϑ_K density | top-1% 1−q_SJ | 1−q_ICN | χ_K | ϑ_K |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for s in ('rim','axis'):
    for f in ('axial','radial','tangential','dilatation'):
        a=imp[f'orig|{s}|{f}']
        out.append(f"| {s} | {f} | {a['sp_sj']:+.2f} | {a['sp_icn']:+.2f} | {a['sp_chi']:+.2f} | {a['sp_theta']:+.2f} | {100*a['top_sj']:.0f}% | {100*a['top_icn']:.0f}% | {100*a['top_chi']:.0f}% | {100*a['top_theta']:.0f}% |")
if anc:
    out.append("\n### anc101\n")
    out.append("| mesh | cells | q_SJ min (corner) | q_ICN min | max χ_K | cells q_SJ<0.5 |")
    out.append("|---|---|---|---|---|---|")
    for m,d in anc.items():
        out.append(f"| {m} | {d['cells']} | {d['qSJ_corner_min']:.3f} | {d['qICN_min']:.3f} | {d['chi_max']:.2f} | {d['below05']} |")
    out.append("")
    out.append("| mesh | field | E_I/‖u‖ | ϑ3/E_I | diag/E_I | Spearman 1−q_SJ | 1−q_ICN | χ_K | ϑ_K | top-1% 1−q_SJ | 1−q_ICN | χ_K | ϑ_K |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m,d in anc.items():
        for f,a in d['fields'].items():
            out.append(f"| {m} | {f} | {a['EI_rel']:.4f} | {a['theta_EI']:.4f} | {a['diag_EI']:.3f} | {a['sp_sj']:+.2f} | {a['sp_icn']:+.2f} | {a['sp_chi']:+.2f} | {a['sp_theta']:+.2f} | {100*a['top_sj']:.0f}% | {100*a['top_icn']:.0f}% | {100*a['top_chi']:.0f}% | {100*a['top_theta']:.0f}% |")
print("\n".join(out))
