"""Package editable source and distributable audit evidence; compile it independently."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
import pymupdf

HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent
NAME='DeltaCode_Final_Qualitative_Revised'
TARGET=ROOT/'paper/DeltaCode_Final_Qualitative_Submission.zip'

def normalized(path):
    doc=pymupdf.open(path)
    return re.sub(r'\s+',' ',''.join(p.get_text(sort=True) for p in doc)).strip()

def run():
    with tempfile.TemporaryDirectory(prefix='deltacode-qual-package-') as temporary:
        top=Path(temporary);man=top/'manuscript';man.mkdir()
        for metadata in ['CITATION.cff','LICENSE']:shutil.copy2(ROOT/metadata,top/metadata)
        for p in (HERE/'manuscript').iterdir():
            if p.is_file() and p.suffix in ['.tex','.bib']:shutil.copy2(p,man/p.name)
        for folder in ['figures','tables']:
            shutil.copytree(HERE/'manuscript'/folder,man/folder)
        for name in ['IEEEtran.cls','IEEEtran.bst']:shutil.copy2(ROOT/'cache/latex'/name,man/name)
        evidence=top/'qualitative';evidence.mkdir()
        omit={'source_records.local.json','source_review_sheet.json','case_review.jsonl'}
        for p in (HERE/'artifacts/qualitative').iterdir():
            if p.is_file() and p.name not in omit:shutil.copy2(p,evidence/p.name)
        shutil.copytree(HERE/'artifacts/manuscript',top/'manuscript_audit')
        (top/'manuscript_audit/package_verification.json').unlink(missing_ok=True)
        scripts=top/'analysis_scripts';scripts.mkdir()
        for p in (HERE/'qualitative_revision').iterdir():
            if p.is_file() and p.suffix in ['.py','.sh','.md','.txt'] and not p.name.startswith(('latex_pass','baseline_pdf')):
                shutil.copy2(p,scripts/p.name)
        # Parent modules and historical inputs are an explicit data-analysis dependency, not hidden in a standalone claim.
        (top/'README.md').write_text('''# DeltaCode: An Empirical Study of Information Retention, Predictive Utility, and Representational Limits in Static Program Edits

This ZIP contains the editable anonymous manuscript and distributable qualitative audit evidence. The paper is compiled independently below. Analysis scripts require their documented location in the preserved DeltaCode parent project, its cohort, representations and saved predictions; this source ZIP is not a replacement for those data.

Compile with `bash build.sh`. Output: `manuscript/DeltaCode_Final_Qualitative_Revised.pdf`.

The complete natural source and full changed-line review sheets remain local because inherited per-record CodeNet licenses are null. Reconstruct them from the licensed preserved cohort using `study.py prepare`. Distributed records retain exact IDs, hashes, vectors, probabilities, witnesses, selected ranks and transparent assistant interpretations. No human annotations or external peer-review claims are supplied. See `analysis_scripts/REPRODUCE.md` and the revision report.
''')
        (top/'build.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/manuscript"
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > build_pass1.log
bibtex DeltaCode_Final_Qualitative_Revised > build_bib.log
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > build_pass2.log
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > build_pass3.log
''')
        env={**os.environ};env.pop('TEXINPUTS',None);env.pop('BSTINPUTS',None)
        process=subprocess.run(['bash',str(top/'build.sh')],env=env,cwd=top,capture_output=True,text=True)
        if process.returncode:raise RuntimeError(process.stdout+process.stderr+(man/'build_pass1.log').read_text()[-3000:])
        built=man/f'{NAME}.pdf';ref=ROOT/'paper'/f'{NAME}.pdf'
        assert normalized(built)==normalized(ref),'Standalone rendered text differs'
        # No references to workspace/user identifiers should appear in the rendered submission.
        assert not re.search(r'/home/|swaminathan|amrita',normalized(built),re.I)
        log=(man/f'{NAME}.log').read_text();assert not re.search(r'Overfull|undefined (references|citations)|LaTeX Warning|^!',log,re.M)
        with zipfile.ZipFile(TARGET,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(top.rglob('*')):
                if not p.is_file():continue
                if p.parent==man and p.suffix not in ['.tex','.bib','.cls','.bst','.pdf']:continue
                if p.parent==man and p.name.startswith('build_'):continue
                archive.write(p,p.relative_to(top))
        with zipfile.ZipFile(TARGET) as archive:assert archive.testzip() is None
        summary={'zip':str(TARGET.relative_to(ROOT)),'sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),'archive_crc':'passed','standalone_compilation':'passed','normalized_rendered_text':'identical to final manuscript','source_redistribution':'full natural source and full diff sheets omitted pending license review','pdf_pages':len(pymupdf.open(built)),'excluded_local_files':sorted(omit)}
        (HERE/'artifacts/manuscript/package_verification.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
